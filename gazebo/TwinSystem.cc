#include <gz/sim/System.hh>
#include <gz/sim/Model.hh>
#include <gz/sim/Link.hh>
#include <gz/sim/Util.hh>
#include <gz/sim/components/Name.hh>
#include <gz/sim/components/Model.hh>
#include <gz/sim/components/JointPosition.hh>
#include <gz/sim/components/JointVelocity.hh>
#include <gz/sim/components/JointPositionReset.hh>
#include <gz/sim/components/JointForceCmd.hh>
#include <ignition/plugin/Register.hh>
#include <ignition/transport/Node.hh>
#include <ignition/msgs/image.pb.h>
#include <ignition/msgs/int32.pb.h>
#include <ignition/msgs/pointcloud_packed.pb.h>
#include <ignition/msgs/camera_info.pb.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace go2 {
using namespace gz::sim;
namespace c = gz::sim::components;
int Connect(const std::string &path) {
  int fd=socket(AF_UNIX,SOCK_STREAM,0); sockaddr_un a{};a.sun_family=AF_UNIX;
  if(path.size()>=sizeof(a.sun_path))throw std::runtime_error("Socket path too long");
  std::strcpy(a.sun_path,path.c_str());
  if(connect(fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))<0)throw std::runtime_error("Cannot connect to Python twin runtime");
  timeval timeout{10,0};setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&timeout,sizeof(timeout));
  setsockopt(fd,SOL_SOCKET,SO_SNDTIMEO,&timeout,sizeof(timeout));return fd;
}
bool Transfer(int fd,void *ptr,size_t n,bool write) {
  auto p=static_cast<char*>(ptr);
  while(n){auto k=write?send(fd,p,n,MSG_NOSIGNAL):recv(fd,p,n,0);if(k<=0)return false;p+=k;n-=k;}return true;
}
struct Packet { uint32_t magic=0x47325457,channel;double time;uint32_t width,height,step,bytes; };
static_assert(sizeof(Packet)==32);
struct Actor {Entity entity;double cx=0,cy=0,rx=0,ry=0,period=1,phase=0,speed=0;std::vector<ignition::math::Vector2d> path;};
struct MovableState {double start_s=0,x=0,y=0,z=0,yaw=0;};
struct MovableObstacle {Entity entity;double cycle_s=0;std::vector<MovableState> states;};

class TwinSystem:public System,public ISystemConfigure,public ISystemPreUpdate {
  int control=-1,sensors=-1;bool initialized=false,failed=false;
  sdf::ElementPtr configuration;
  Entity base=kNullEntity;std::vector<Entity> joints;std::vector<double> initial;
  std::vector<Actor> actors;
  std::vector<MovableObstacle> movables;
  std::atomic<int> movableShift{0};
  std::mutex sendMutex;ignition::transport::Node node;
  void OnMovableShift(const ignition::msgs::Int32 &msg) {
    movableShift.store(msg.data());
  }
  void SendCameraInfo(uint32_t channel,const ignition::msgs::CameraInfo &msg) {
    if(msg.intrinsics().k_size()!=9)return;
    std::array<double,9> k;
    for(int i=0;i<9;i++)k[i]=msg.intrinsics().k(i);
    Packet p;p.channel=channel;p.time=msg.header().stamp().sec()+msg.header().stamp().nsec()*1e-9;
    p.width=msg.width();p.height=msg.height();p.step=0;p.bytes=sizeof(k);
    std::lock_guard<std::mutex> lock(sendMutex);
    if(sensors>=0){Transfer(sensors,&p,sizeof(p),true);Transfer(sensors,k.data(),sizeof(k),true);}
  }
  void CameraInfo(const ignition::msgs::CameraInfo &msg) {SendCameraInfo(5,msg);}
  void DepthCameraInfo(const ignition::msgs::CameraInfo &msg) {SendCameraInfo(7,msg);}
  void Image(uint32_t channel,const ignition::msgs::Image &msg) {
    Packet p;p.channel=channel;p.time=msg.header().stamp().sec()+msg.header().stamp().nsec()*1e-9;
    p.width=msg.width();p.height=msg.height();p.step=msg.step();p.bytes=msg.data().size();
    std::lock_guard<std::mutex> lock(sendMutex);
    if(sensors>=0){Transfer(sensors,&p,sizeof(p),true);Transfer(sensors,const_cast<char*>(msg.data().data()),p.bytes,true);}
  }
  void Cloud(const ignition::msgs::PointCloudPacked &msg) {
    std::array<int,3> offsets{-1,-1,-1};
    for(auto &f:msg.field())for(int i=0;i<3;i++)if(f.name()==std::string(1,"xyz"[i]))offsets[i]=f.offset();
    if(msg.is_bigendian()||offsets[0]<0||offsets[1]<0||offsets[2]<0)return;
    std::vector<float> xyz;xyz.reserve(msg.width()*msg.height()*3);
    for(uint32_t y=0;y<msg.height();y++)for(uint32_t x=0;x<msg.width();x++){
      size_t start=y*msg.row_step()+x*msg.point_step();std::array<float,3> point;
      bool ok=true;for(int i=0;i<3;i++){if(start+offsets[i]+4>msg.data().size()){ok=false;break;}std::memcpy(&point[i],msg.data().data()+start+offsets[i],4);ok&=std::isfinite(point[i]);}
      if(ok)xyz.insert(xyz.end(),point.begin(),point.end());
    }
    Packet p;p.channel=3;p.time=msg.header().stamp().sec()+msg.header().stamp().nsec()*1e-9;p.width=xyz.size()/3;p.height=1;p.step=p.width*12;p.bytes=xyz.size()*4;
    std::lock_guard<std::mutex> lock(sendMutex);if(sensors>=0){Transfer(sensors,&p,sizeof(p),true);Transfer(sensors,xyz.data(),p.bytes,true);}
  }
 public:
  ~TwinSystem() override {node.Unsubscribe("/twin/rgbd/image");node.Unsubscribe("/twin/rgbd/depth_image");node.Unsubscribe("/twin/lidar/points");node.Unsubscribe("/twin/overview/image");node.Unsubscribe("/twin/rgbd/camera_info");node.Unsubscribe("/twin/depth_raw/depth_image");node.Unsubscribe("/twin/depth_raw/camera_info");node.Unsubscribe("/twin/movable_shift");if(control>=0)close(control);if(sensors>=0)close(sensors);}
  void Configure(const Entity &,const std::shared_ptr<const sdf::Element> &sdf,EntityComponentManager &,EventManager &) override {
    configuration=sdf->Clone();
  }
  void Setup(EntityComponentManager &ecm) {
    auto config=configuration;control=Connect(config->Get<std::string>("control_socket"));sensors=Connect(config->Get<std::string>("sensor_socket"));
    Model robot(ecm.EntityByComponents(c::Model(),c::Name("go2")));base=robot.LinkByName(ecm,"base");
    if(base==kNullEntity)throw std::runtime_error("Go2 base is missing");Link(base).EnableVelocityChecks(ecm);
    for(auto item=config->GetElement("joint");item;item=item->GetNextElement("joint")){
      auto id=robot.JointByName(ecm,item->Get<std::string>("name"));if(id==kNullEntity)throw std::runtime_error("Go2 joint is missing");
      joints.push_back(id);initial.push_back(item->Get<double>("initial"));
      ecm.CreateComponent(id,c::JointPosition());ecm.CreateComponent(id,c::JointVelocity());
    }
    if(joints.size()!=12)throw std::runtime_error("Expected twelve Go2 joints");
    for(auto item=config->GetElement("actor");item;item=item->GetNextElement("actor")){
      Actor a;a.entity=ecm.EntityByComponents(c::Model(),c::Name(item->Get<std::string>("name")));
      if(item->HasElement("waypoint")){
        for(auto point=item->GetElement("waypoint");point;point=point->GetNextElement("waypoint"))a.path.push_back(point->Get<ignition::math::Vector2d>());
        a.speed=item->Get<double>("speed_mps");
      }else{auto center=item->Get<ignition::math::Vector2d>("center"),radius=item->Get<ignition::math::Vector2d>("radius");a.cx=center.X();a.cy=center.Y();a.rx=radius.X();a.ry=radius.Y();a.period=item->Get<double>("period");}
      a.phase=item->Get<double>("phase",0).first;actors.push_back(a);
    }
    if(config->HasElement("movable")){
      for(auto item=config->GetElement("movable");item;item=item->GetNextElement("movable")){
        MovableObstacle m;m.entity=ecm.EntityByComponents(c::Model(),c::Name(item->Get<std::string>("name")));
        m.cycle_s=item->Get<double>("cycle_s",0).first;
        for(auto st=item->GetElement("state");st;st=st->GetNextElement("state")){
          MovableState ms;
          ms.start_s=st->Get<double>("start_s",0).first;
          ms.x=st->Get<double>("x",0).first;
          ms.y=st->Get<double>("y",0).first;
          ms.z=st->Get<double>("z",0).first;
          ms.yaw=st->Get<double>("yaw",0).first;
          m.states.push_back(ms);
        }
        if(m.entity!=kNullEntity&&!m.states.empty())movables.push_back(m);
      }
    }
    std::function<void(const ignition::msgs::Image&)> rgb=[this](auto &m){Image(1,m);},depth=[this](auto &m){Image(2,m);},overview=[this](auto &m){Image(4,m);};
    node.Subscribe("/twin/rgbd/image",rgb);node.Subscribe("/twin/rgbd/depth_image",depth);node.Subscribe("/twin/overview/image",overview);node.Subscribe("/twin/lidar/points",&TwinSystem::Cloud,this);
    node.Subscribe("/twin/rgbd/camera_info",&TwinSystem::CameraInfo,this);
    std::function<void(const ignition::msgs::Image&)> rawDepth=[this](auto &m){Image(6,m);};
    node.Subscribe("/twin/depth_raw/depth_image",rawDepth);
    node.Subscribe("/twin/depth_raw/camera_info",&TwinSystem::DepthCameraInfo,this);
    node.Subscribe("/twin/movable_shift",&TwinSystem::OnMovableShift,this);
  }
  void PreUpdate(const UpdateInfo &info,EntityComponentManager &ecm) override {
    if(info.paused)return;
    if(control<0)Setup(ecm);
    double t=std::chrono::duration<double>(info.simTime).count();
    if(!initialized){for(size_t i=0;i<joints.size();i++)ecm.SetComponentData<c::JointPositionReset>(joints[i],{initial[i]});initialized=true;return;}
    for(auto &a:actors){double x,y,yaw;
      if(a.path.empty()){double phase=a.phase+2*M_PI*t/a.period;x=a.cx+a.rx*cos(phase);y=a.cy+a.ry*sin(phase);yaw=atan2(a.ry*cos(phase),-a.rx*sin(phase));}
      else{double length=0;for(size_t i=0;i<a.path.size();i++)length+=(a.path[(i+1)%a.path.size()]-a.path[i]).Length();double d=fmod(t*a.speed+a.phase,length);size_t i=0;for(;i+1<a.path.size();i++){double l=(a.path[i+1]-a.path[i]).Length();if(d<l)break;d-=l;}auto delta=a.path[(i+1)%a.path.size()]-a.path[i];auto xy=a.path[i]+delta*(d/delta.Length());x=xy.X();y=xy.Y();yaw=atan2(delta.Y(),delta.X());}
      Model(a.entity).SetWorldPoseCmd(ecm,ignition::math::Pose3d(x,y,0,0,0,yaw));
    }
    int shift=movableShift.load();
    for(auto &m:movables){
      double local_t=m.cycle_s>0?fmod(t,m.cycle_s):t;
      size_t idx=0;
      for(size_t i=0;i<m.states.size();i++)if(local_t>=m.states[i].start_s)idx=i;
      if(shift!=0)idx=(idx+static_cast<size_t>((shift%static_cast<int>(m.states.size())+static_cast<int>(m.states.size()))%static_cast<int>(m.states.size())))%m.states.size();
      const auto &st=m.states[idx];
      Model(m.entity).SetWorldPoseCmd(ecm,ignition::math::Pose3d(st.x,st.y,0,0,0,st.yaw));
    }
    std::vector<double> state(38+3*actors.size(),0.);state[0]=t;auto p=worldPose(base,ecm);auto q=p.Rot();
    for(size_t i=0;i<actors.size();i++){
      auto position=worldPose(actors[i].entity,ecm).Pos();
      for(int axis=0;axis<3;axis++)state[38+3*i+axis]=position[axis];
    }
    state[1]=p.Pos().X();state[2]=p.Pos().Y();state[3]=p.Pos().Z();state[4]=q.W();state[5]=q.X();state[6]=q.Y();state[7]=q.Z();
    auto linear=Link(base).WorldLinearVelocity(ecm).value_or(ignition::math::Vector3d::Zero);
    auto angular=q.RotateVectorReverse(Link(base).WorldAngularVelocity(ecm).value_or(ignition::math::Vector3d::Zero));
    for(int i=0;i<3;i++){state[8+i]=linear[i];state[11+i]=angular[i];}
    for(size_t i=0;i<joints.size();i++){
      auto jp=ecm.Component<c::JointPosition>(joints[i]);auto jv=ecm.Component<c::JointVelocity>(joints[i]);
      if(!jp||!jv||jp->Data().empty()||jv->Data().empty())return;
      state[14+i]=jp->Data()[0];state[26+i]=jv->Data()[0];
    }
    std::array<double,12> torque{};
    if(!failed&&(!Transfer(control,state.data(),state.size()*sizeof(double),true)||!Transfer(control,torque.data(),sizeof(torque),false))){failed=true;ignerr<<"Python control connection closed; joint forces disabled"<<std::endl;}
    for(size_t i=0;i<joints.size();i++)ecm.SetComponentData<c::JointForceCmd>(joints[i],{std::isfinite(torque[i])?std::clamp(torque[i],-23.5,23.5):0.});
  }
};
}
IGNITION_ADD_PLUGIN(go2::TwinSystem,gz::sim::System,go2::TwinSystem::ISystemConfigure,go2::TwinSystem::ISystemPreUpdate)
