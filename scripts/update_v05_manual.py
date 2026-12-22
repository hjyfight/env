"""Refresh the existing V0.5 Word manual using verified live screenshots."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import subprocess

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph


ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / 'docs/交付文件/V0.5重新截图'
OUT = ROOT / 'docs/交付文件/仿真环境使用说明_V0.5.docx'
BACKUP = ROOT / '.work/v05_manual_original.docx'
TEMPLATE_COMMIT = '1ca4f64a8bce7ce4bd8e34910271ab6662950c1c'


def rewrite(p, text):
    properties = deepcopy(p.runs[0]._r.rPr) if p.runs and p.runs[0]._r.rPr is not None else None
    p.clear()
    run = p.add_run(text)
    if properties is not None:
        run._r.insert(0, properties)
    return p


def insert_after(doc, anchor, text='', style=None, model=None):
    p = doc.add_paragraph(style=style)
    if model is not None and model._p.pPr is not None:
        p._p.insert(0, deepcopy(model._p.pPr))
    anchor._p.addnext(p._p)
    if text:
        rewrite(p, text)
        if model is not None and model.runs and model.runs[0]._r.rPr is not None:
            p.runs[0]._r.insert(0, deepcopy(model.runs[0]._r.rPr))
    return p


def figure_after(doc, anchor, filename, caption, caption_model):
    p = insert_after(doc, anchor)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(str(MEDIA / filename), width=Cm(16))
    return insert_after(doc, p, caption, model=caption_model)


def main():
    evidence = json.loads((MEDIA / '代码与页面核对记录.json').read_text())
    assert evidence['version'] == 'V0.5'
    for name, digest in evidence['source_sha256'].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name
    for name, digest in evidence['artifacts_sha256'].items():
        assert hashlib.sha256((MEDIA / name).read_bytes()).hexdigest() == digest, name
    assert evidence['event_list_check']['result'] == 'passed'
    assert evidence['legacy_event_time_display_check'] == 'passed'
    if not BACKUP.exists():
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        # Always start with the original manual, even after the refreshed one is committed.
        BACKUP.write_bytes(subprocess.check_output(
            ['git', 'show', f'{TEMPLATE_COMMIT}:{OUT.relative_to(ROOT).as_posix()}'], cwd=ROOT,
        ))
    doc = Document(BACKUP)
    doc.core_properties.title = '仿真环境使用说明 V0.5'
    doc.core_properties.subject = '最新 V0.5 独立实例实拍：感知融合、环境建模与时序场景变化'
    doc.core_properties.comments = '截图源代码提交：' + evidence['base_commit']
    for table in doc.tables:
        for row in table.rows:
            if row.cells[0].text == '编制日期':
                rewrite(row.cells[1].paragraphs[0], '2026年12月20日')
    replacements = {
        '图4-1': ('fusion_full.png', 16),
        '图4-2': ('modeling_full.png', 16),
        '图5-1 ': ('fusion_detect.png', 15),
        '图5-2 ': ('fusion_tracks.png', 15),
        '图5-3 ': ('fusion_cloud.png', 15),
        '图5-4 ': ('fusion_depth.png', 14),
        '图5-5 ': ('fusion_metrics.png', 16),
        '图5-6 ': ('preview_fusion.jpg', 16),
        '图5-7 ': ('modeling_map.png', 14),
        '图5-8 ': ('modeling_camera.png', 15),
        '图5-9 ': ('modeling_tracks.png', 15),
        '图5-10 ': ('preview_modeling.jpg', 15),
        '图5-11 ': ('map_modeling.png', 12),
    }
    changed = []
    for prefix, (filename, width) in replacements.items():
        captions = [p for p in doc.paragraphs if p.text.startswith(prefix)]
        assert len(captions) == 1, prefix
        caption = captions[0]
        previous = caption._p.getprevious()
        assert previous is not None and previous.findall('.//' + qn('w:drawing')), prefix
        picture_p = Paragraph(previous, caption._parent)
        picture_p.clear()
        picture_p.paragraph_format.keep_with_next = True
        picture_p.add_run().add_picture(str(MEDIA / filename), width=Cm(width))
        caption.paragraph_format.keep_with_next = False
        changed.append({'caption': caption.text, 'file': filename})

    paragraphs = doc.paragraphs
    caption_model = next(p for p in paragraphs if p.text.startswith('图5-9 '))
    body_model = next(p for p in paragraphs if p.text.startswith('第三步：观察目标位置'))
    for p in paragraphs:
        if p.text.startswith('融合页主要展示点云与融合结果'):
            rewrite(p, '感知融合页隐藏“环境占据地图”和“时序场景变化”卡片；'
                    '建模页将占据地图优先排列，并在页面底部显示“时序场景变化”。'
                    '页面不显示仿真秒数、时长、实时倍率或频率等时间信息。')
        elif p.text.startswith('此时访问 http://127.0.0.1:8893'):
            fusion_port = evidence['instances']['fusion']['port']
            modeling_port = evidence['instances']['modeling']['port']
            note = insert_after(doc, p,
                f'本说明页面截图来自V0.5分支提交{evidence["base_commit"][:7]}的独立实例。'
                '本次核对时，既有8891/8892服务来自.work/run_v10的V1.0代码，使用Gazebo引擎；'
                'V0.5独立实例使用MuJoCo。端口号本身不能证明版本。'
                '核对时使用未占用端口分别启动两套环境，并确认融合页不出现空地图卡片、'
                '建模页包含“时序场景变化”面板。本次截图使用以下命令（分别在两个终端运行）：',
                model=body_model)
            command_model = next(q for q in paragraphs if q.text == 'bash environments/fusion/run.sh --port 8893')
            note = insert_after(doc, note, f'bash environments/fusion/run.sh --port {fusion_port}', model=command_model)
            note = insert_after(doc, note, f'bash environments/modeling/run.sh --port {modeling_port}', model=command_model)
            insert_after(doc, note,
                f'分别访问http://127.0.0.1:{fusion_port}和http://127.0.0.1:{modeling_port}。'
                '新启动后刷新页面；本次核验同时比对服务返回的HTML与当前源码、进程工作目录和环境配置。',
                model=body_model)
        elif p.text.startswith('第三步：观察目标位置、变化事件统计'):
            rewrite(p, '第三步：在页面底部查看“时序场景变化”。顶部统计显示累计事件数、'
                    '本帧新增占据格和清除格；事件列表只显示目标ID和事件类型，'
                    '包括“出现”“位置变化”“跟踪结束”，不显示仿真秒数。'
                    '事件来自感知跟踪与占据地图更新，列表最多显示最近4条。点击录制，完成后停止。')
        elif p.text.startswith('图5-10 '):
            rewrite(p, '图5-11  环境建模录制预览画面（画面不显示时间）')
        elif p.text.startswith('图5-11 '):
            rewrite(p, '图5-12  环境建模导出的基础占据地图')

    # Add a readable close-up of the new panel alongside the modeling example.
    anchor = next(p for p in doc.paragraphs if p.text.startswith('图5-9 '))
    figure_after(doc, anchor, 'modeling_events_detail.png',
                 '图5-10  时序场景变化事件列表（不显示仿真秒数）', caption_model)
    for image in changed:
        if image['file'] == 'preview_modeling.jpg':
            image['caption'] = '图5-11  环境建模录制预览画面（画面不显示时间）'
        elif image['file'] == 'map_modeling.png':
            image['caption'] = '图5-12  环境建模导出的基础占据地图'
    changed.append({'caption': '图5-10  时序场景变化事件列表（不显示仿真秒数）',
                    'file': 'modeling_events_detail.png'})
    area_table = next(t for t in doc.tables if t.cell(0, 0).text == '区域')
    row = area_table.add_row()
    for index, text in enumerate([
        '时序场景变化', '建模页底部；累计事件、新增占据格、清除格及最近事件',
        '按目标ID核对出现、位置变化或跟踪结束；事件列表不显示仿真秒数',
    ]):
        row.cells[index].text = text
        model_cell = area_table.rows[1].cells[index]
        row.cells[index]._tc.get_or_add_tcPr().clear()
        for child in model_cell._tc.get_or_add_tcPr():
            row.cells[index]._tc.get_or_add_tcPr().append(deepcopy(child))
        for p in row.cells[index].paragraphs:
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = Pt(15)
            for run in p.runs:
                run.font.size = Pt(10.5)
                fonts = OxmlElement('w:rFonts')
                fonts.set(qn('w:eastAsia'), '宋体')
                run._r.get_or_add_rPr().append(fonts)
    # Keep whole table rows on one page and prevent pictures from breaking away from captions.
    for table in doc.tables:
        table.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for row in table.rows:
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    for p in doc.paragraphs:
        if p.text.startswith('表'):
            p.paragraph_format.keep_with_next = True
    controls = next(t for t in doc.tables if t.cell(0, 0).text == '控件')
    for index, row in enumerate(controls.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = index < len(controls.rows) - 1
    # Static contents page numbers are refreshed after rendering by the review step.
    staged = ROOT / '.work/仿真环境使用说明_V0.5.docx'
    doc.save(staged)
    check = Document(staged)
    assert len(check.inline_shapes) == 17
    assert any(p.text.startswith('图5-10  时序场景变化') for p in check.paragraphs)
    assert not any('融合页主要展示点云与融合结果' in p.text for p in check.paragraphs)
    shutil.copy2(staged, OUT)
    (MEDIA / 'Word图片更新清单.json').write_text(json.dumps({
        'word': str(OUT), 'replaced_images': 13, 'added_images': 1,
        'retained_installation_images': 3, 'images': changed,
        'source_commit': evidence['base_commit'],
        'verification': {'word_sha256': hashlib.sha256(OUT.read_bytes()).hexdigest(),
                         'embedded_images': len(check.inline_shapes)},
    }, ensure_ascii=False, indent=2))
    print(f'Updated {OUT}: 13 replaced screenshots, 1 new scene-change panel')


if __name__ == '__main__':
    main()
