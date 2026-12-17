
from pathlib import Path
import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

ROOT = Path(__file__).parent
TEMPLATE_DIR = ROOT / "templates"

# Template coordinates are based on the supplied 1442x2048 Calligraphr PNGs.
# The displayed source artwork uses a 1024x1453 coordinate grid.
BASE_SCALE_X = 1442 / 1024
BASE_SCALE_Y = 2048 / 1453
X_EDGES = [20, 143, 266, 389, 512, 635, 758, 881, 1003]
ROWS_P1 = [
    (79, 105, 239), (239, 265, 399),
    (399, 425, 558), (558, 584, 718),
    (718, 744, 878), (878, 904, 1038),
    (1038, 1064, 1197), (1197, 1223, 1357),
]
ROWS_P2 = [(79, 105, 239)]
CHARS_P1 = [
    "ЁАБВГД", "ЕЖЗИЙК",
    "ЛМНОПРСТ", "УФХЦЧШЩЪ", "ЫЬЭЮЯабв",
    "гдежзийк", "лмнопрст", "уфхцчшщъ",
]
CHARS_P2 = ["ыьэюяё"]
ALL_CHARS = "".join(CHARS_P1) + "".join(CHARS_P2)

def image_to_bgr(upload):
    # iPhone photos often store rotation in EXIF instead of rotating pixels.
    pil = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def marker_centers(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    regions = [
        (0, 0, int(w*.15), int(h*.13)),
        (int(w*.85), 0, w, int(h*.13)),
        (0, int(h*.87), int(w*.15), h),
        (int(w*.85), int(h*.87), w, h),
    ]
    centers = []
    for x1, y1, x2, y2 in regions:
        roi = gray[y1:y2, x1:x2]
        _, th = cv2.threshold(roi, 110, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 700:
                continue
            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
            if len(approx) != 4:
                continue
            x, y, cw, ch = cv2.boundingRect(approx)
            ratio = cw / max(ch, 1)
            if .78 <= ratio <= 1.22:
                candidates.append((area, x + cw/2 + x1, y + ch/2 + y1))
        if not candidates:
            raise ValueError(
                "Не найден один из четырёх угловых маркеров. "
                "Загрузите полную страницу, не обрезайте углы и не закрывайте маркеры."
            )
        _, cx, cy = max(candidates, key=lambda item: item[0])
        centers.append([cx, cy])
    return np.float32(centers)

def align_page(uploaded, reference):
    src = marker_centers(uploaded)
    dst = marker_centers(reference)
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        uploaded, matrix, (reference.shape[1], reference.shape[0]),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

def get_cell_specs(page_index, ref_width, ref_height):
    sx = ref_width / 1024.0
    sy = ref_height / 1453.0
    rows = ROWS_P1 if page_index == 0 else ROWS_P2
    chars_rows = CHARS_P1 if page_index == 0 else CHARS_P2
    specs = []
    for row_index, chars in enumerate(chars_rows):
        header_top, header_bottom, glyph_bottom = rows[row_index]
        for col_index, char in enumerate(chars):
            x1 = round(X_EDGES[col_index] * sx)
            x2 = round(X_EDGES[col_index + 1] * sx)
            y1 = round(header_bottom * sy)
            y2 = round(glyph_bottom * sy)
            mx = max(5, round(7 * sx))
            my = max(5, round(6 * sy))
            specs.append({
                "char": char,
                "box": (x1 + mx, y1 + my, x2 - mx, y2 - my)
            })
    return specs

def extract_handwriting(aligned, reference, box, threshold, min_component_area):
    """Extract only ink added by the user, suppressing the printed template.

    A signed reference-minus-photo difference is more reliable than absdiff:
    handwriting normally darkens the paper, while alignment/lighting noise can
    make pixels either brighter or darker. A small local normalization removes
    slow illumination gradients without treating the printed grid as ink.
    """
    x1, y1, x2, y2 = box
    actual = cv2.cvtColor(aligned[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    original = cv2.cvtColor(reference[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    # Correct small exposure/illumination differences between scan and template.
    actual_f = actual.astype(np.float32)
    original_f = original.astype(np.float32)
    actual_bg = cv2.GaussianBlur(actual_f, (0, 0), 17)
    original_bg = cv2.GaussianBlur(original_f, (0, 0), 17)
    normalized_actual = actual_f - actual_bg + 245.0
    normalized_ref = original_f - original_bg + 245.0

    # Signed difference keeps strokes that darken the template and rejects
    # bright paper/lighting variations that absdiff used to mistake for ink.
    delta = normalized_ref - normalized_actual
    delta = cv2.GaussianBlur(delta, (3, 3), 0)
    ink_threshold = float(threshold)
    mask = np.where(delta >= ink_threshold, 255, 0).astype(np.uint8)

    # Remove printed horizontal/vertical rules, which can survive imperfect
    # perspective alignment. Use long kernels relative to the cell dimensions.
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, mask.shape[1] // 2), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, mask.shape[0] // 2)))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk)
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk)
    mask = cv2.subtract(mask, cv2.bitwise_or(horizontal, vertical))

    # Join tiny breaks in pen strokes, then remove isolated sensor/compression noise.
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1
    )
    mask = cv2.medianBlur(mask, 3)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    clean = np.zeros_like(mask)
    # Scale the noise floor with cell size while preserving small dots/diacritics.
    area_floor = max(1, min(int(min_component_area), 3))
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        width = int(stats[idx, cv2.CC_STAT_WIDTH])
        height = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if area >= area_floor and (area >= 3 or width >= 2 or height >= 2):
            clean[labels == idx] = 255

    ys, xs = np.where(clean > 0)
    if len(xs) < 6:
        return None
    pad = 3
    xa, xb = max(0, xs.min()-pad), min(clean.shape[1], xs.max()+pad+1)
    ya, yb = max(0, ys.min()-pad), min(clean.shape[0], ys.max()+pad+1)
    return clean[ya:yb, xa:xb]

def process_pages(page1, page2, threshold, min_component_area):
    glyphs = {}
    report = []
    for page_index, uploaded in enumerate((page1, page2)):
        ref_path = TEMPLATE_DIR / f"template_{page_index+1}.png"
        reference = cv2.imread(str(ref_path))
        if reference is None:
            raise RuntimeError(f"Не найден эталонный шаблон: {ref_path}")
        aligned = align_page(uploaded, reference)
        specs = get_cell_specs(page_index, reference.shape[1], reference.shape[0])
        for spec in specs:
            bitmap = extract_handwriting(
                aligned, reference, spec["box"], threshold, min_component_area
            )
            char = spec["char"]
            if bitmap is None:
                report.append({"Символ": char, "Результат": "Не найден"})
            else:
                glyphs[char] = bitmap
                report.append({"Символ": char, "Результат": "Найден"})
    return glyphs, report

def make_font(glyph_images, family_name):
    units = 1000
    fb = FontBuilder(units, isTTF=True)
    glyph_names = [".notdef", "space"] + [f"uni{ord(ch):04X}" for ch in ALL_CHARS]
    fb.setupGlyphOrder(glyph_names)
    fb.setupCharacterMap({ord(ch): f"uni{ord(ch):04X}" for ch in ALL_CHARS})

    glyf = {}
    hmtx = {}

    # Missing-glyph box.
    pen = TTGlyphPen(None)
    pen.moveTo((70, 0)); pen.lineTo((530, 0)); pen.lineTo((530, 700)); pen.lineTo((70, 700)); pen.closePath()
    pen.moveTo((130, 60)); pen.lineTo((130, 640)); pen.lineTo((470, 640)); pen.lineTo((470, 60)); pen.closePath()
    glyf[".notdef"] = pen.glyph()
    hmtx[".notdef"] = (600, 0)

    pen = TTGlyphPen(None)
    glyf["space"] = pen.glyph()
    hmtx["space"] = (300, 0)

    for char in ALL_CHARS:
        name = f"uni{ord(char):04X}"
        bitmap = glyph_images.get(char)
        if bitmap is None:
            pen = TTGlyphPen(None)
            glyf[name] = pen.glyph()
            hmtx[name] = (600, 0)
            continue

        contours, hierarchy = cv2.findContours(
            bitmap, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            pen = TTGlyphPen(None)
            glyf[name] = pen.glyph()
            hmtx[name] = (600, 0)
            continue

        valid = [c for c in contours if len(c) >= 3 and abs(cv2.contourArea(c)) >= 2]
        if not valid:
            pen = TTGlyphPen(None)
            glyf[name] = pen.glyph()
            hmtx[name] = (600, 0)
            continue

        points = np.vstack([c.reshape(-1, 2) for c in valid])
        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)
        bw, bh = max(1, max_x-min_x), max(1, max_y-min_y)
        scale = 700.0 / bh
        left = 45
        pen = TTGlyphPen(None)
        hierarchy_row = hierarchy[0] if hierarchy is not None else []

        for i, contour in enumerate(contours):
            if len(contour) < 3 or abs(cv2.contourArea(contour)) < 2:
                continue
            epsilon = max(0.65, cv2.arcLength(contour, True) * 0.001)
            approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            if len(approx) < 3:
                continue

            depth = 0
            parent = int(hierarchy_row[i][3]) if len(hierarchy_row) else -1
            while parent != -1:
                depth += 1
                parent = int(hierarchy_row[parent][3])

            # Outer contours clockwise in font coordinates; holes counter-clockwise.
            oriented_area = cv2.contourArea(approx.reshape(-1, 1, 2), oriented=True)
            want_positive_in_image = (depth % 2 == 0)
            if (oriented_area > 0) != want_positive_in_image:
                approx = approx[::-1]

            coords = [
                (
                    int(round(left + (x-min_x)*scale)),
                    int(round((max_y-y)*scale))
                )
                for x, y in approx
            ]
            pen.moveTo(coords[0])
            for point in coords[1:]:
                pen.lineTo(point)
            pen.closePath()

        glyf[name] = pen.glyph()
        advance = int(max(420, min(1400, bw*scale + 100)))
        hmtx[name] = (advance, 0)

    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=850, descent=-200)
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": family_name + " Regular 1.0",
        "fullName": family_name + " Regular",
        "psName": "".join(ch for ch in family_name if ch.isalnum()) + "-Regular",
        "version": "Version 1.0",
    })
    fb.setupOS2(
        sTypoAscender=850, sTypoDescender=-200, sTypoLineGap=0,
        usWinAscent=850, usWinDescent=200, usWeightClass=400, usWidthClass=5
    )
    fb.setupPost()
    fb.setupMaxp()
    output = io.BytesIO()
    fb.save(output)
    return output.getvalue()

def contact_sheet(glyphs):
    cols, cw, ch = 8, 130, 145
    rows = max(1, (len(glyphs)+cols-1)//cols)
    canvas = Image.new("RGB", (cols*cw, rows*ch), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        label_font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        label_font = ImageFont.load_default()
    for i, (char, bitmap) in enumerate(glyphs.items()):
        x, y = (i % cols)*cw, (i // cols)*ch
        glyph = Image.fromarray(bitmap).convert("L")
        glyph.thumbnail((95, 100))
        canvas.paste(glyph, (x+(cw-glyph.width)//2, y+5))
        draw.text((x+cw//2-8, y+110), char, fill="black", font=label_font)
    return canvas

st.set_page_config(page_title="Handwriting to Font", page_icon="✍️", layout="wide")
st.title("✍️ Handwriting to Font")
st.write("Сфотографируйте или загрузите две заполненные страницы Calligraphr, проверьте буквы и создайте собственный TTF-шрифт. Подходит для iPhone, iPad и компьютера.")

with st.sidebar:
    st.header("Параметры обработки")
    threshold = st.slider("Порог выделения чернил", 8, 100, 26, 1,
                          help="Если тонкие штрихи пропадают — уменьшите порог. Если появляется шум — увеличьте.")
    min_area = st.slider("Удаление мелкого шума", 1, 20, 2, 1)
    family = st.text_input("Название шрифта", "My Handwriting")
    st.divider()
    st.caption("Совет: используйте тёмную ручку, ровный скан и сохраняйте все четыре угловых маркера.")

with st.expander("Инструкция перед загрузкой", expanded=True):
    st.markdown("""
    1. Заполните обе страницы тёмной ручкой.
    2. Не обрезайте угловые квадратные маркеры и QR-коды.
    3. Сканируйте обе страницы целиком с разрешением желательно от 200 dpi.
    4. На iPhone можно сделать снимок прямо в Safari или выбрать фото из приложения «Фото».
    5. Загрузите первую и вторую страницы в соответствующие поля.
    """)

col1, col2 = st.columns(2)
with col1:
    st.markdown("**Страница 1**")
    camera1 = st.camera_input("Сфотографировать страницу 1", key="camera1")
    upload1 = st.file_uploader("Или выбрать фото страницы 1", type=["png", "jpg", "jpeg"], key="page1")
    file1 = camera1 or upload1
with col2:
    st.markdown("**Страница 2**")
    camera2 = st.camera_input("Сфотографировать страницу 2", key="camera2")
    upload2 = st.file_uploader("Или выбрать фото страницы 2", type=["png", "jpg", "jpeg"], key="page2")
    file2 = camera2 or upload2

if file1 and file2:
    if st.button("Распознать рукописные буквы", type="primary", use_container_width=True):
        try:
            with st.spinner("Выравниваю страницы, компенсирую освещение и извлекаю штрихи..."):
                p1 = image_to_bgr(file1)
                p2 = image_to_bgr(file2)
                glyphs, report = process_pages(p1, p2, threshold, min_area)
                st.session_state["glyphs"] = glyphs
                st.session_state["report"] = report
                st.session_state.pop("font_bytes", None)
        except Exception as exc:
            st.error(f"Не удалось обработать шаблон: {exc}")

if "glyphs" in st.session_state:
    glyphs = st.session_state["glyphs"]
    report = st.session_state["report"]
    found = len(glyphs)
    missing = len(ALL_CHARS) - found
    st.subheader("Результаты распознавания")
    a, b, c = st.columns(3)
    a.metric("Найдено букв", f"{found} / {len(ALL_CHARS)}")
    b.metric("Не найдено", missing)
    c.metric("Заполненность", f"{found/len(ALL_CHARS)*100:.0f}%")
    st.progress(found / len(ALL_CHARS))
    if missing:
        st.warning("Некоторые символы не обнаружены. Проверьте скан, измените порог выделения и повторите распознавание. Отсутствующие глифы в TTF будут пустыми.")
    else:
        st.success("Все символы обнаружены.")

    st.subheader("Контактный лист")
    if glyphs:
        st.image(contact_sheet(glyphs), use_container_width=True)
    with st.expander("Отчёт по всем символам"):
        st.dataframe(report, use_container_width=True, hide_index=True)

    st.subheader("Просмотр отдельного символа")
    if glyphs:
        selected = st.selectbox("Выберите букву", list(glyphs.keys()))
        st.image(glyphs[selected], caption=f"Извлечённая буква «{selected}»", width=260)

    st.subheader("Создание шрифта")
    st.caption("Все 66 символов кириллицы будут включены в Unicode-карту. Если символ не был найден, его глиф останется пустым.")
    if st.button("Собрать файл TTF", type="primary", use_container_width=True):
        try:
            with st.spinner("Создаю контуры и таблицы TrueType..."):
                st.session_state["font_bytes"] = make_font(glyphs, family.strip() or "My Handwriting")
            st.success("TTF-файл успешно сформирован.")
        except Exception as exc:
            st.error(f"Ошибка при создании TTF: {exc}")

    if "font_bytes" in st.session_state:
        filename = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in family.strip()) or "My_Handwriting"
        st.download_button(
            "⬇ Скачать готовый шрифт (.ttf)",
            data=st.session_state["font_bytes"],
            file_name=filename + ".ttf",
            mime="font/ttf",
            use_container_width=True
        )
else:
    st.info("Сначала загрузите обе заполненные страницы.")
    st.image(str(TEMPLATE_DIR / "template_1.png"), caption="Эталонный шаблон — страница 1", width=300)
    st.image(str(TEMPLATE_DIR / "template_2.png"), caption="Эталонный шаблон — страница 2", width=300)

st.divider()
st.caption("Важно: при использовании опубликованной веб-версии фотографии временно передаются на сервер приложения для обработки. Не загружайте изображения, содержащие личные или конфиденциальные данные.")
