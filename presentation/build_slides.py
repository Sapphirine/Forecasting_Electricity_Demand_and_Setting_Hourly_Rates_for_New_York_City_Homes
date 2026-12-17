"""Build the editable NYC Grid presentation and a matching, searchable vector PDF.

Run from the checkout with the publication dependencies. All plotted values
come from the project ledgers. The Office charts have local Excel workbooks.
The two outputs use the site's Source Sans 3, with no system font dependency.
"""

from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
import re
from struct import pack
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo

from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont
from lxml import etree
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.opc.package import Part
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont as ReportFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "dashboard/assets"
OUT = ROOT / "deliverables"
VAL = ROOT / "outputs/validation"
TITLE = "Weather-Informed Electricity Pricing for Residential Demand Management in New York City"
AUTHORS = "Calvin Chou, Rayna Liu, and Grace Yao"
TYPEFACE = "Source Sans 3"
W, H = 960, 540
NAVY, INK, BLUE, CYAN = "091F35", "122A41", "015EA9", "29B9E6"
TEAL, RED, AMBER = "007761", "B92F45", "A95700"
PAPER, WHITE, LINE, MUTED = "F2F6FA", "FFFFFF", "CDDAE6", "4A647B"
PALE, COOL, SLATE, SKY = "E4F5F1", "E5F1FD", "809AB2", "ACDFF6"
FACES = {False: "SourceSans3-Regular", True: "SourceSans3-Bold"}
STAMP = (2026, 12, 17, 0, 0, 0)


def csv(name, index=None):
    return pd.read_csv(VAL / f"{name}.csv", index_col=index)


def rgb(hex_color):
    return RGBColor.from_string(hex_color)


def element(tag, **attributes):
    node = OxmlElement(tag)
    node.attrib.update(attributes)
    return node


def office_font(data):
    """Wrap an installable, static TTF in the EOT v2 header used by PowerPoint."""
    font = TTFont(BytesIO(data), recalcTimestamp=False)
    table = font["OS/2"]
    if table.fsType:
        raise ValueError("Check font embedding permissions before changing the font.")
    labels = bytearray()
    for name_id in (1, 2, 5, 4):
        name = font["name"].getDebugName(name_id).encode("utf-16le")
        labels.extend(pack("<H", len(name)) + name + bytes(2))
    labels.extend(bytes(2))
    ranges = [getattr(table, f"ulUnicodeRange{i}") for i in range(1, 5)]
    ranges.extend([table.ulCodePageRange1, table.ulCodePageRange2])
    header = pack(
        "<4I10sBBIHH7I18x",
        82 + len(labels) + len(data),
        len(data),
        0x20001,
        0,
        font.getTableData("OS/2")[32:42],
        1,
        0,
        table.usWeightClass,
        table.fsType,
        0x504C,
        *ranges,
        font["head"].checkSumAdjustment,
    )
    return header + labels + data


def register_fonts(ppt):
    """Use complete regular and bold instances so recipients can edit the text."""
    tree = ppt.part._element
    tree.set("embedTrueTypeFonts", "1")
    tree.set("saveSubsetFonts", "0")
    tree.find(qn("p:sldSz")).set("type", "screen16x9")
    collection = element("p:embeddedFontLst")
    tree.insert_element_before(collection, "p:defaultTextStyle", "p:extLst")
    font_ref = element("p:embeddedFont")
    collection.append(font_ref)
    font_ref.append(element("p:font", typeface=TYPEFACE, charset="0"))
    for number, (weight, style) in enumerate([(400, "regular"), (700, "bold")], 1):
        variable = TTFont(ASSETS / "source-sans-3.ttf", recalcTimestamp=False)
        fixed = instantiateVariableFont(
            variable, {"wght": weight}, updateFontNames=True
        )
        buf = BytesIO()
        fixed.save(buf)
        pdfmetrics.registerFont(
            ReportFont(FACES[style == "bold"], BytesIO(buf.getvalue()))
        )
        part = Part(
            PackURI(f"/ppt/fonts/font{number}.fntdata"),
            "application/x-fontdata",
            ppt.part.package,
            blob=office_font(buf.getvalue()),
        )
        relationship = ppt.part.relate_to(
            part,
            "http://schemas.openxmlformats.org/officeDocument/2006/relationships/font",
        )
        font_ref.append(element("p:" + style, **{qn("r:id"): relationship}))


def office_theme(data):
    """Make the same colors available when adding charts or text in PowerPoint."""
    theme = etree.fromstring(data)
    theme.set("name", "NYC Grid")
    colors = theme.find(".//" + qn("a:clrScheme"))
    colors.set("name", "NYC Grid")
    for slot, color in {
        "dk1": INK,
        "lt1": WHITE,
        "dk2": NAVY,
        "lt2": PAPER,
        "accent1": BLUE,
        "accent2": TEAL,
        "accent3": CYAN,
        "accent4": AMBER,
        "accent5": RED,
        "accent6": SLATE,
        "hlink": BLUE,
        "folHlink": TEAL,
    }.items():
        component = colors.find(qn("a:" + slot))
        component.clear()
        component.append(element("a:srgbClr", val=color))
    scheme = theme.find(".//" + qn("a:fontScheme"))
    scheme.set("name", TYPEFACE)
    for face in scheme.iter(qn("a:latin")):
        face.set("typeface", TYPEFACE)
    return etree.tostring(
        theme, encoding="UTF-8", xml_declaration=True, standalone=True
    )


def normalized_package(data):
    """Keep both the presentation and the embedded workbooks byte reproducible."""
    buf = BytesIO()
    with ZipFile(BytesIO(data)) as original, ZipFile(buf, "w") as out:
        for name in sorted(original.namelist()):
            payload = original.read(name)
            if name.endswith(".xlsx"):
                payload = normalized_package(payload)
            elif name == "docProps/core.xml":
                payload = re.sub(
                    rb"\d\d\d\d-\d\d-\d\dT\d\d:\d\d:\d\dZ",
                    b"2026-12-17T00:00:00Z",
                    payload,
                )
            elif name.startswith("ppt/theme/theme") and name.endswith(".xml"):
                payload = office_theme(payload)
            info = ZipInfo(name, date_time=STAMP)
            info.external_attr = 0o644 << 16
            out.writestr(info, payload, compress_type=ZIP_DEFLATED, compresslevel=9)
    return buf.getvalue()


class Deck:
    def __init__(self):
        self.ppt = Presentation()
        self.ppt.slide_width, self.ppt.slide_height = Pt(W), Pt(H)
        meta = self.ppt.core_properties
        meta.title, meta.author = TITLE, AUTHORS
        meta.created = meta.modified = datetime(*STAMP)
        meta.last_modified_by = "EECS E6893"
        meta.subject = "D4 / New York City electricity pricing"
        meta.keywords = "ResStock, NYISO, tariff, demand response"
        register_fonts(self.ppt)
        self.pdf_data = BytesIO()
        self.pdf = Canvas(
            self.pdf_data, pagesize=(W, H), pageCompression=1, invariant=1
        )
        self.pdf.setTitle(meta.title)
        self.pdf.setAuthor(meta.author)
        self.slide = None
        notes = (ROOT / "presentation/speaker-notes.md").read_text()
        self.notes = re.split(r"^## ", notes, flags=re.M)[1:]
        self.area = pd.read_parquet(VAL / "market_hours.parquet").tz_convert(
            "America/New_York"
        )
        self.profiles = len(pd.read_csv(ROOT / "data/citywide/cohort.csv"))
        self.paired = csv("paired_years/forecast_summary", "cohort").loc[
            ["first 250 homes", "other 250 homes"]
        ]
        self.retail = (
            csv("paired_years/retail_summary")
            .query("period == 'all'")
            .set_index("reference")
        )

    def new(self, title, bg=WHITE):
        if self.slide is not None:
            self.pdf.showPage()
        self.slide = self.ppt.slides.add_slide(self.ppt.slide_layouts[6])
        self.slide.name = title
        self.n = len(self.ppt.slides)
        fill = self.slide.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(bg)
        self.pdf.setFillColor("#" + bg)
        self.pdf.rect(0, 0, W, H, fill=1, stroke=0)
        self.pdf.bookmarkPage(f"slide{self.n}")
        self.pdf.addOutlineEntry(title, f"slide{self.n}")
        self.slide.notes_slide.notes_text_frame.text = (
            self.notes[self.n - 1].strip().replace("**", "")
        )

    def shape(self, kind, x, y, w, h, color, name="Rule"):
        s = self.slide.shapes.add_shape(kind, Pt(x), Pt(y), Pt(w), Pt(h))
        s.name = name
        s.shadow.inherit = False
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(color)
        s.line.fill.background()
        return s

    def rect(self, x, y, w, h, c, name="Section background"):
        self.shape(MSO_SHAPE.RECTANGLE, x, y, w, h, c, name)
        self.pdf.setFillColor("#" + c)
        self.pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def dot(self, x, y, r, c):
        self.shape(MSO_SHAPE.OVAL, x - r, y - r, 2 * r, 2 * r, c, "Point")
        self.pdf.setFillColor("#" + c)
        self.pdf.circle(x, H - y, r, fill=1, stroke=0)

    def line(self, x1, y1, x2, y2, c=LINE, stroke=1):
        s = self.slide.shapes.add_connector(
            MSO_CONNECTOR.STRAIGHT, Pt(x1), Pt(y1), Pt(x2), Pt(y2)
        )
        s.name = "Rule"
        s.shadow.inherit = False
        s.line.color.rgb = rgb(c)
        s.line.width = Pt(stroke)
        self.pdf.setStrokeColor("#" + c)
        self.pdf.setLineWidth(stroke)
        self.pdf.line(x1, H - y1, x2, H - y2)

    def text(self, x, y, text, size=18, c=INK, bold=False, w=None, align="left"):
        value = str(text)
        face = FACES[bold]
        width = pdfmetrics.stringWidth(value, face, size)
        limit = W - x - 24 if w is None else w
        if width > limit + 0.5:
            raise ValueError(f"Slide {self.n}, {width:.1f} > {limit:.1f} pt: {value}")
        box_width = min(limit, width + 12) if align == "left" else limit
        box = self.slide.shapes.add_textbox(
            Pt(x), Pt(y), Pt(box_width), Pt(size * 1.27)
        )
        box.name = value[:82]
        frame = box.text_frame
        frame.margin_top = frame.margin_bottom = frame.margin_left = (
            frame.margin_right
        ) = 0
        frame.auto_size = None
        frame.word_wrap = False
        frame.vertical_anchor = MSO_ANCHOR.TOP
        p = frame.paragraphs[0]
        p.space_before = p.space_after = Pt(0)
        p.alignment = {
            "left": PP_ALIGN.LEFT,
            "center": PP_ALIGN.CENTER,
            "right": PP_ALIGN.RIGHT,
        }[align]
        run = p.add_run()
        run.text = value
        run.font.name, run.font.bold, run.font.size = TYPEFACE, bold, Pt(size)
        run.font.color.rgb = rgb(c)
        run._r.get_or_add_rPr().set("kern", "400000")
        x += (box_width - width) * {"left": 0, "center": 0.5, "right": 1}[align]
        self.pdf.setFillColor("#" + c)
        self.pdf.setFont(face, size)
        self.pdf.drawString(x, H - y - size * 0.864, value)

    def lines(self, x, y, lines, size=18, dy=27, **kwargs):
        for i, s in enumerate(lines):
            self.text(x, y + dy * i, s, size, **kwargs)

    def photo(self, path, x, y, w, h, alt):
        """Use matching centered picture crops in the two document formats."""
        with Image.open(path) as image:
            aspect = image.width / image.height
        scale = max(w / aspect, h)
        sw, sh = scale * aspect, scale
        pic = self.slide.shapes.add_picture(str(path), Pt(x), Pt(y), Pt(w), Pt(h))
        pic.name = path.stem
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        pic.crop_left = pic.crop_right = max(0, (1 - w / sw) / 2)
        pic.crop_top = pic.crop_bottom = max(0, (1 - h / sh) / 2)
        self.pdf.saveState()
        frame = self.pdf.beginPath()
        frame.rect(x, H - y - h, w, h)
        self.pdf.clipPath(frame, stroke=0)
        # ReportLab identifiers otherwise depend on the absolute image path.
        self.pdf.drawImage(
            ImageReader(BytesIO(path.read_bytes())),
            x + (w - sw) / 2,
            H - y - h + (h - sh) / 2,
            sw,
            sh,
        )
        self.pdf.restoreState()

    def save(self):
        if self.n != 10 or self.n != len(self.notes):
            raise ValueError("Check the ten-slide script.")
        self.pdf.showPage()
        self.pdf.save()
        buf = BytesIO()
        self.ppt.save(buf)
        pptx = normalized_package(buf.getvalue())
        OUT.mkdir(exist_ok=True)
        (OUT / "slides.pptx").write_bytes(pptx)
        (OUT / "slides.pdf").write_bytes(self.pdf_data.getvalue())

    def plot(self, kind, x, y, w, h, label, categories, values, low, high):
        """Leave labels as editable slide text, with the data series in Office."""
        data = CategoryChartData()
        data.categories = list(categories)
        data.add_series(label, [float(v) for v in values])
        shape = self.slide.shapes.add_chart(kind, Pt(x), Pt(y), Pt(w), Pt(h), data)
        shape.name = label
        shape._element.nvGraphicFramePr.cNvPr.set("descr", label)
        chart = shape.chart
        chart.has_legend = False
        chart.has_title = False
        chart.font.name = TYPEFACE
        for axis in (chart.category_axis, chart.value_axis):
            axis.has_major_gridlines = False
            axis.visible = False
        chart.value_axis.minimum_scale = low
        chart.value_axis.maximum_scale = high
        # Explicit inner bounds keep the axes aligned to nearby text and rules.
        space = chart._chartSpace
        area = space.find(".//" + qn("c:plotArea"))
        layout = element("c:layout")
        manual = element("c:manualLayout")
        for key, value in [
            ("layoutTarget", "inner"),
            ("xMode", "edge"),
            ("yMode", "edge"),
            ("x", "0"),
            ("y", "0"),
            ("w", "1"),
            ("h", "1"),
        ]:
            manual.append(element("c:" + key, val=value))
        layout.append(manual)
        area.insert(0, layout)
        for parent in (area, space):
            fmt = element("c:spPr")
            fmt.append(element("a:noFill"))
            edge = element("a:ln")
            edge.append(element("a:noFill"))
            fmt.append(edge)
            if parent is space:
                space.insert_element_before(fmt, "c:txPr", "c:externalData")
            else:
                parent.append(fmt)
        return chart

    def trend(self, x, y, w, h, label, categories, values, low, high, color, weight=3):
        points = list(values)
        chart = self.plot(
            XL_CHART_TYPE.LINE, x, y, w, h, label, categories, points, low, high
        )
        series = chart.series[0]
        series.smooth = False
        series.format.line.color.rgb = rgb(color)
        series.format.line.width = Pt(weight)
        # A category line runs from boundary to boundary, without half-day padding.
        axis = chart._chartSpace.find(".//" + qn("c:valAx"))
        axis.append(element("c:crossBetween", val="midCat"))
        path = self.pdf.beginPath()
        for i, value in enumerate(points):
            xx = x + w * i / (len(points) - 1)
            yy = H - y - h + h * (value - low) / (high - low)
            (path.moveTo if not i else path.lineTo)(xx, yy)
        self.pdf.saveState()
        self.pdf.setLineJoin(1)
        self.pdf.setLineCap(1)
        self.pdf.setStrokeColor("#" + color)
        self.pdf.setLineWidth(weight)
        self.pdf.drawPath(path, stroke=1)
        self.pdf.restoreState()

    def bars(
        self,
        x,
        first,
        w,
        pitch,
        label,
        categories,
        values,
        colors,
        high,
        low=0,
        gap=150,
    ):
        """PowerPoint orders category bars from bottom to top by default."""
        values, categories = list(values), list(categories)
        chart = self.plot(
            XL_CHART_TYPE.BAR_CLUSTERED,
            x,
            first - pitch / 2,
            w,
            pitch * len(values),
            label,
            categories[::-1],
            values[::-1],
            low,
            high,
        )
        chart.plots[0].gap_width = gap
        series = chart.series[0]
        series.invert_if_negative = False
        series.format.line.fill.background()
        thickness = pitch / (1 + gap / 100)
        zero = x - w * low / (high - low)
        for i, (value, color) in enumerate(zip(values, colors, strict=True)):
            point = series.points[len(values) - i - 1]
            point.format.fill.solid()
            point.format.fill.fore_color.rgb = rgb(color)
            point.format.line.fill.background()
            width = w * value / (high - low)
            self.pdf.setFillColor("#" + color)
            self.pdf.rect(
                zero,
                H - first - i * pitch - thickness / 2,
                width,
                thickness,
                fill=1,
                stroke=0,
            )

    def brand(self, x, y, size=25):
        """Reproduce the website's small four-column mark as native paths."""
        # Coordinates follow dashboard/assets/grid.svg, in a 40-unit view box.
        for color, points in [
            ("39C6F1", [(3, 35), (3, 19), (9, 15), (9, 35)]),
            ("39C6F1", [(12, 35), (12, 10), (18, 5), (18, 35)]),
            ("39C6F1", [(21, 35), (21, 16), (27, 12), (27, 35)]),
            ("39C6F1", [(30, 35), (30, 8), (36, 3), (36, 35)]),
            (
                NAVY,
                [
                    (2, 26),
                    (13, 17),
                    (21, 22),
                    (37, 9),
                    (37, 14),
                    (21, 27),
                    (13, 22),
                    (2, 31),
                ],
            ),
            (
                WHITE,
                [
                    (2, 27),
                    (13, 18),
                    (21, 23),
                    (37, 10),
                    (37, 13),
                    (21, 26),
                    (13, 21),
                    (2, 30),
                ],
            ),
        ]:
            factor = size / 40
            builder = self.slide.shapes.build_freeform(*points[0], scale=Pt(factor))
            builder.add_line_segments(points[1:], close=True)
            shape = builder.convert_to_shape(Pt(x), Pt(y))
            shape.name = "NYC Grid mark"
            shape.shadow.inherit = False
            shape.fill.solid()
            shape.fill.fore_color.rgb = rgb(color)
            shape.line.fill.background()
            path = self.pdf.beginPath()
            for i, (u, v) in enumerate(points):
                (path.lineTo if i else path.moveTo)(x + u * factor, H - y - v * factor)
            path.close()
            self.pdf.setFillColor("#" + color)
            self.pdf.drawPath(path, fill=1, stroke=0)

    def head(self, section, context, title, subtitle=None):
        self.new(title)
        self.rect(0, 0, W, 45, NAVY)
        self.brand(35, 10, 26)
        self.text(68, 12, "NYC", 18, WHITE, True)
        self.text(105, 12, "Grid", 18, CYAN, True)
        self.line(152, 12, 152, 33, "3E5B74")
        self.text(172, 14, section.upper(), 15, SKY, True, w=160)
        self.text(365, 14, context, 15, WHITE, w=464, align="right")
        self.line(848, 12, 848, 33, "3E5B74")
        self.text(863, 14, f"{self.n:02d} / 10", 15, WHITE, True, w=60, align="right")
        self.text(36, 67, title, 33, NAVY, True, w=888)
        if subtitle:
            self.text(37, 120, subtitle, 18, MUTED, w=887)

    def foot(self, message):
        self.rect(0, 469, W, 71, PAPER)
        self.line(0, 469, W, 469)
        self.rect(37, 491, 4, 27, BLUE, "Takeaway")
        self.text(55, 493, message, 18, NAVY, True, w=870)


def cover(d):
    d.new(TITLE, NAVY)
    d.photo(
        ASSETS / "new-york.jpg",
        624,
        0,
        336,
        305,
        "Manhattan and the Williamsburg Bridge at dusk. See dashboard/assets/CREDITS.txt.",
    )
    d.brand(35, 23, 30)
    d.text(
        75,
        29,
        "COLUMBIA UNIVERSITY     /     EECS E6893 BIG DATA ANALYTICS",
        14,
        SKY,
        True,
    )
    d.lines(
        35,
        87,
        [
            "Weather-Informed Electricity Pricing",
            "for Residential Demand Management",
            "in New York City",
        ],
        33,
        48,
        c=WHITE,
        bold=True,
        w=574,
    )
    d.line(37, 245, 579, 245, "35526B")
    d.text(37, 270, "DEMAND FORECASTS AND PURCHASES", 15, CYAN, True)
    first, second = d.paired.procurement_saving_usd
    d.lines(
        37,
        305,
        [
            "We fit demand models on 2012 data. For two groups of",
            "250 simulated homes in 2018, weather forecasts saved",
            f"the supplier ${first:.2f} and ${second:.2f} on fractional orders.",
        ],
        20,
        30,
        c=WHITE,
        w=555,
    )
    d.text(37, 437, AUTHORS, 19, WHITE, True, w=555)
    d.text(
        37,
        473,
        "Topic D4    /    Smart grid pricing strategy    /    Fall 2026",
        15,
        SKY,
    )
    demand = d.area.zone_j_mw
    peak = demand.idxmax()
    series = demand.loc[str(peak.date())]
    if peak.hour != 16 or len(series) != 24:
        raise ValueError("Review the New York City peak annotation.")
    d.line(624, 305, 624, H, "35526B")
    d.text(647, 324, f"NYC LOAD    /    {peak.strftime('%b %-d, %Y')}", 14, SKY, True)
    d.text(647, 352, f"{series.max():,.0f} megawatts", 25, WHITE, True)
    x, y, w, h, lo, hi = 648, 398, 279, 75, 7000, 11500
    px, py = x + w * peak.hour / 23, y + h - h * (series.max() - lo) / (hi - lo)
    d.line(x, y + h, x + w, y + h, "41647D")
    d.line(px, y, px, y + h, "41647D")
    d.trend(
        x,
        y,
        w,
        h,
        "Hourly Zone J demand (MW)",
        series.index.strftime("%H:%M"),
        series,
        lo,
        hi,
        CYAN,
        2.6,
    )
    d.dot(px, py, 4, WHITE)
    d.text(647, 487, "Midnight", 13, SKY)
    d.text(772, 487, "4 p.m. peak", 13, WHITE, True, w=130, align="center")
    d.text(897, 487, "11 p.m.", 13, SKY, w=42, align="right")


def sources(d):
    d.head(
        "Data",
        "New York City    /    Simulations and meter readings",
        "Two groups of homes shared one test year",
        "The groups had no homes in common. Both faced the same 2018 weather and wholesale prices.",
    )
    cycles = pd.read_csv(ROOT / "data/weather/klga_gfs_mos.csv.gz").runtime.nunique()
    for x, t in [(37, "SOURCE"), (301, "COVERAGE"), (561, "ROLE IN THE STUDY")]:
        d.text(x, 178, t, 14, MUTED, True)
    d.line(37, 206, 923, 206, SLATE)
    for i, (source, scope, role) in enumerate(
        [
            (
                "NREL ResStock 2025.1",
                "Two groups of 250 homes",
                "2012 training and 2018 forecasts",
            ),
            (
                "NREL ResStock 2024.2",
                f"{d.profiles:,} simulated homes",
                "Separate 100-home pricing study",
            ),
            ("NYISO", "11 New York zones", "Hourly load and wholesale prices"),
            (
                "National Weather Service",
                f"{cycles:,} forecast cycles",
                "LaGuardia archive for the 2018 test",
            ),
            (
                "Manhattan meters",
                "390 apartments",
                "2019 to 2021 data for the 2022 test",
            ),
        ]
    ):
        y = 218 + 49 * i
        d.text(37, y, source, 18, INK, True, w=250)
        d.text(301, y, scope, 18, BLUE, True, w=244)
        d.text(561, y, role, 18, INK, w=360)
        if i < 4:
            d.line(37, y + 35, 923, y + 35)
    records = len(d.area) * d.profiles / 1e6
    d.foot(
        f"For {d.profiles:,} homes, we summed {4 * records:.1f} million quarter-hours into {records:.1f} million hourly records."
    )


def gates(d):
    d.head(
        "Methods",
        "Decision times    /    New York local time",
        "The supplier buys power before setting retail rates",
        "We add weather to either forecast, both or neither. All four cases face the same wholesale prices.",
    )
    d.text(37, 181, "DAY BEFORE DELIVERY", 14, MUTED, True)
    d.text(734, 181, "DELIVERY DAY", 14, MUTED, True)
    d.line(703, 174, 703, 340)
    d.line(46, 258, 914, 258, LINE, 2)
    for x, clock, major, label in [
        (37, "4 a.m.", True, ["Place the", "energy order"]),
        (202, "5 a.m.", False, ["Day-ahead", "market closes"]),
        (364, "11 a.m.", False, ["Usual release", "of market prices"]),
        (539, "4 p.m.", True, ["Set hourly", "retail rates"]),
        (734, "Hourly", True, ["Settle any surplus", "or shortfall"]),
    ]:
        color = BLUE if major else MUTED
        d.text(x, 213, clock, 24, color, True)
        d.dot(x + 9, 258, 7 if major else 4, color)
        d.lines(x, 278, label, 18, 27, c=INK, bold=major, w=180)
    d.rect(37, 364, 886, 83, NAVY)
    d.text(
        55,
        376,
        "Cost ($) = [order × day-ahead price + (use − order) × real-time price] / 1,000",
        20,
        WHITE,
        True,
        w=850,
    )
    d.text(
        55,
        411,
        "Order and use in kWh, prices in $/MWh. Surplus energy earns the real-time price.",
        16,
        SKY,
    )
    d.foot(
        "A supplier can allocate part of a larger order. We round stand-alone bids to whole megawatts."
    )


def accuracy(d):
    first, second = d.paired.itertuples()
    measured = csv("measured/scores").query("family == 'direct'").set_index("model")
    values = [
        first.history_mae_kwh,
        first.weather_mae_kwh,
        second.history_mae_kwh,
        second.weather_mae_kwh,
    ]
    d.head(
        "Forecasts",
        "Hourly demand    /    Mean absolute error by portfolio",
        "Weather cut error by over 40% in both simulations",
        "We fit ridge models on 2012 data. In 2018 we updated each group’s load history and held the coefficients fixed.",
    )
    d.text(37, 177, "Two groups of 250 simulated homes", 21, NAVY, True)
    d.text(
        37,
        211,
        f"January 8 to December 31, 2018    /    {first.hours:,} hours",
        16,
        MUTED,
    )
    categories = [
        "First group, history",
        "First group, add forecast",
        "Second group, history",
        "Second group, add forecast",
    ]
    d.bars(
        240,
        267,
        221,
        49,
        "Hourly portfolio mean absolute error (kWh)",
        categories,
        values,
        [BLUE, TEAL, BLUE, TEAL],
        18,
        gap=165,
    )
    d.line(37, 341, 565, 341)
    for i, value in enumerate(values):
        y = 256 + 49 * i
        added = bool(i % 2)
        group = "First" if i < 2 else "Second"
        if not added:
            d.text(37, y, group, 17, NAVY, True, w=71)
        d.text(
            108, y, "Add forecast" if added else "Load history", 17, INK, added, w=129
        )
        d.text(
            468,
            y,
            f"{value:.2f} kWh",
            17,
            TEAL if added else INK,
            True,
            w=95,
            align="right",
        )
    d.line(595, 166, 595, 441)
    d.text(628, 177, "390 metered apartments", 21, NAVY, True)
    n = measured.at["selected_issued", "hours"]
    d.text(628, 211, f"Manhattan, 2022    /    {n:,} hours", 16, MUTED)
    for i, (model, label) in enumerate(
        [("past", "Demand and past weather"), ("issued", "Add weather forecasts")]
    ):
        y = 258 + 98 * i
        err = measured.at["selected_" + model, "mae_kwh"]
        d.text(628, y, label, 17, MUTED)
        d.text(628, y + 29, f"{err:.2f} kWh", 30, TEAL if i else BLUE, True)
    d.foot(
        "We tested forecasts on metered demand. Household responses to new prices are simulated."
    )


def arrow(d, x, y, width=28):
    d.line(x, y, x + width, y, BLUE, 1.8)
    d.line(x + width - 6, y - 5, x + width, y, BLUE, 1.8)
    d.line(x + width - 6, y + 5, x + width, y, BLUE, 1.8)


def system(d):
    d.head(
        "Technology",
        "System design    /    Batch processing and event replay",
        "From hourly readings to a household bill",
        "The offline dashboard reads saved results. A separate event replay tests late readings and restarts.",
    )
    logged = json.loads((ROOT / "outputs/stream/evidence.json").read_text())
    for i, (verb, stack, role) in enumerate(
        [
            ("Align data", "Arrow and Spark SQL", "Hourly Parquet files"),
            ("Forecast", "scikit-learn", "Day-ahead orders"),
            ("Set rates", "PyTorch and SciPy", "Appliance schedules"),
            ("Settle", "Python and D3", "Bills and charts"),
        ]
    ):
        x = 37 + i * 227
        d.text(x, 187, verb, 23, NAVY, True)
        d.text(x, 229, stack, 17, BLUE, True, w=202)
        d.text(x, 257, role, 17, MUTED, w=202)
        if i < 3:
            arrow(d, x + 160, 201, 36)
    d.line(37, 310, 923, 310)
    d.text(37, 334, "CRASH RECOVERY", 15, BLUE, True)
    for i, (action, detail) in enumerate(
        [
            ("Append readings", "Journal each event"),
            ("Commit to SQLite", f"{logged['microbatch_events']} events per batch"),
            ("Replay corrections", "Keep prior bill versions"),
        ]
    ):
        x = 37 + 307 * i
        d.text(x, 375, action, 20, NAVY, True)
        d.text(x, 408, detail, 17, MUTED)
        if i < 2:
            arrow(d, x + 222, 388, 42)
    d.foot(
        f"After a forced restart, all {logged['hourly_settlements']:,} hourly costs and {logged['household_bills']:,} bills matched the batch results."
    )


def benchmarks(d):
    spark = (
        csv("spark/summary").query("homes==250000 and phase=='gcs'").set_index("query")
    )
    trials = csv("matched/tariffs").query("batch==12854").set_index("engine")
    scan = spark.loc[["july_timestamp", "july_partition"], "median"].tolist()
    schedule = trials.loc[["numpy", "cuda"], "seconds"].tolist()
    d.head(
        "Technology",
        "Performance    /    Median of three runs after warm-up",
        "Selecting July’s files nearly halved the query time",
        "We timed cloud storage reads and appliance scheduling separately. Each comparison kept its inputs fixed.",
    )
    d.line(477, 173, 477, 438)
    for x, name, title, detail, labels, values, measure in [
        (
            37,
            "DATAPROC SPARK",
            "Read July from cloud storage",
            f"{250000 * len(d.area) / 1e9:.2f} billion rows in a year of repeated profiles",
            ["Timestamp", "Month filter"],
            scan,
            "July scan time (s)",
        ),
        (
            505,
            "VERTEX AI",
            "Compare household schedules",
            f"{trials.at['cuda', 'schedules'] / 1e6:.1f} million schedules for {d.profiles:,} homes",
            ["NumPy CPU", "A100 GPU"],
            schedule,
            "End-to-end schedule time (s)",
        ),
    ]:
        d.text(x, 177, name, 15, BLUE, True)
        d.text(x, 210, title, 22, NAVY, True, w=414)
        d.text(x, 250, detail, 17, MUTED, w=417)
        d.bars(
            x + 111,
            322,
            207,
            67,
            measure,
            labels,
            values,
            [SLATE, TEAL],
            max(values),
            gap=172,
        )
        for j, (label, value) in enumerate(zip(labels, values)):
            y = 310 + 67 * j
            d.text(x, y, label, 17, INK, bool(j), w=106)
            d.text(
                x + 324,
                y - 2,
                f"{value:.2f} s",
                20,
                TEAL if j else INK,
                True,
                w=89,
                align="right",
            )
    d.foot(
        f"At the same batch size, the GPU ran {schedule[0] / schedule[1]:.2f} times as fast. Setup took {trials.at['cuda', 'setup_s']:.2f} of its {schedule[1]:.2f} seconds."
    )


def purchase(d):
    effect = csv("nested/100/effects", "pair").loc["HW"]
    daily = csv("nested/100/daily")
    days = pd.to_datetime(daily.date)
    series = daily.HW_purchase_usd.cumsum()
    bid = (
        csv("bid_increments")
        .query("source=='ResStock' and pair=='original' and homes==100")
        .iloc[0]
    )
    d.head(
        "Results",
        "2018    /    Two separate pricing simulations",
        "Nearly all the savings came from the morning order",
        "Each group received part of a larger purchase. We held demand fixed to measure the order savings.",
    )
    d.text(
        37,
        179,
        "100 homes    /    Cumulative order savings, July to December",
        20,
        NAVY,
        True,
    )
    x, y, w, h, lo, hi = 89, 228, 465, 169, -10, 135
    for tick in [0, 40, 80, 120]:
        yy = y + h - h * (tick - lo) / (hi - lo)
        d.line(x, yy, x + w, yy, LINE if tick else SLATE, 1)
        d.text(32, yy - 9, f"${tick}", 15, MUTED, w=45, align="right")
    for i in days[days.dt.day.eq(1)].index:
        xx = x + w * i / (len(days) - 1)
        d.text(xx - 12, 411, days.iloc[i].strftime("%b"), 15, MUTED)
    d.trend(
        x,
        y,
        w,
        h,
        "Cumulative order savings (USD)",
        daily.date,
        series,
        lo,
        hi,
        TEAL,
        2.7,
    )
    d.dot(x + w, y + h - h * (series.iloc[-1] - lo) / (hi - lo), 4, TEAL)
    d.line(588, 169, 588, 442)
    spring = d.retail.loc["spring_2012"]
    prior = d.retail.loc["strip_2017"]
    d.text(
        619, 172, f"First 250 homes    /    {spring.days} days", 19, NAVY, True, w=305
    )
    d.text(619, 202, f"${spring.order_usd:.2f} on the order", 25, TEAL, True, w=305)
    d.lines(
        619,
        244,
        [
            f"Shifts cost {-spring.response_usd * 100:.1f}¢ at the 2012 reference",
            f"rate and saved {prior.response_usd * 100:.1f}¢ at the 2017 rate.",
        ],
        17,
        26,
        w=305,
    )
    d.line(619, 306, 923, 306)
    d.text(619, 321, f"100 homes    /    {effect.days:.0f} days", 19, NAVY, True, w=305)
    d.text(
        619,
        351,
        f"${effect.purchase_usd:.2f} of ${effect.combined_usd:.2f}",
        25,
        TEAL,
        True,
        w=305,
    )
    d.lines(
        619,
        393,
        [
            f"Shifts in use saved ${effect.response_usd:.5f}. The five",
            f"best days accounted for ${effect.top5_net_usd:.2f} in total.",
        ],
        17,
        26,
        w=305,
    )
    d.foot(
        f"Stand-alone orders saved ${bid.standalone_usd:.2f} in both studies. Every bid rounded to zero megawatts."
    )


def rates(d):
    rows = csv("nested/100/rates/summary", "policy").loc[
        ["cost", "peak", "tou_matched"]
    ]
    d.head(
        "Results",
        "100 simulated homes    /    July to December 2018",
        "Peaks rose on 10 days with a penalty and 35 without",
        "We fixed the order and expected receipts. Participating homes could delay appliance use by up to three hours.",
    )
    categories = ["Cost only", "Cost and peak", "Evening premium"]
    d.text(37, 182, "PRICE RULE", 14, MUTED, True)
    d.text(235, 182, "DAYS WITH A HIGHER PEAK", 14, MUTED, True)
    d.text(567, 182, "MEAN PEAK CUT", 14, MUTED, True, w=154, align="right")
    d.text(742, 182, "ENERGY COST SAVED", 14, MUTED, True, w=181, align="right")
    d.line(37, 211, 923, 211, SLATE)
    d.rect(29, 281, 902, 67, PALE, "Peak-aware tariff")
    d.bars(
        235,
        246,
        183,
        69,
        "Days with higher daily peak than flat",
        categories,
        rows.worse_days,
        [RED, TEAL, BLUE],
        35,
        gap=228,
    )
    for i, ((_, row), name) in enumerate(zip(rows.iterrows(), categories)):
        y = 234 + 69 * i
        color = TEAL if i == 1 else INK
        d.text(37, y, name, 19, color, True, w=191)
        d.text(
            435,
            y,
            f"{row.worse_days:.0f} days",
            19,
            RED if i == 0 else color,
            True,
            w=91,
            align="right",
        )
        d.text(
            566,
            y,
            f"{row.average_cut_kw:.3f} kW",
            19,
            color,
            True,
            w=155,
            align="right",
        )
        d.text(748, y, f"${row.saving_usd:.2f}", 19, color, True, w=175, align="right")
    d.text(
        37,
        428,
        "Every comparison uses flat prices as the baseline over 184 days. The evening premium runs from 4 to 9 p.m.",
        16,
        MUTED,
    )
    d.foot(
        f"Both the peak penalty and the evening premium left the six-month maximum at {rows.at['peak', 'peak_kw']:.3f} kW."
    )


def heating(d):
    d.head(
        "Results",
        f"{d.profiles:,} simulated homes    /    July to December 2018",
        "A lower daily peak can miss the statewide peak",
        "We compared hourly and flat rates with the same controller. The heat pump scenario covers all 12,854 homes.",
    )
    values = [
        csv(f"thermal/{case}/responses", "response").loc["joint"]
        for case in ["cooling", "upgrade12"]
    ]
    d.text(37, 188, "EQUIPMENT", 14, MUTED, True)
    for x, key, date in [
        (242, "DAILY PEAK", "Average of 184 days"),
        (484, "AT STATE PEAK", d.area.nyca_mw.idxmax().strftime("%B %-d at %-I p.m.")),
        (715, "AT CITY PEAK", d.area.zone_j_mw.idxmax().strftime("%B %-d at %-I p.m.")),
    ]:
        d.text(x, 188, key, 14, MUTED, True, w=205)
        d.text(x, 216, date, 16, MUTED, w=206)
    d.line(37, 252, 923, 252, SLATE)
    d.rect(468, 334, 218, 72, "FCE9EE", "Higher heat-pump demand")
    for i, (label, row) in enumerate(
        zip(["Original cooling", "All heat pumps"], values)
    ):
        y = 277 + 78 * i
        d.text(37, y, label, 20, NAVY, True, w=186)
        for x, delta in zip([242, 484, 715], [row.cut_kw, row.nyca_kw, row.zone_j_kw]):
            result = ("Down " if delta >= 0 else "Up ") + f"{abs(delta):.1f} kW"
            d.text(x, y, result, 20, TEAL if delta >= 0 else RED, True, w=198)
        if i == 0:
            d.line(37, y + 52, 923, y + 52)
    d.text(
        37,
        425,
        "The two peak hours come from observed grid demand. The changes refer to the simulated homes.",
        16,
        MUTED,
    )
    d.foot(
        "With smaller equipment, at least one home missed the comfort range in almost every hour."
    )


def protection(d):
    upper = (
        csv("nested/100/recovery")
        .query(
            "period=='season' and order=='W' and scope=='any_hour' and reference=='development' and allowance==0.02"
        )
        .iloc[0]
    )
    peak = csv("nested/100/rates/summary", "policy").loc["peak"]
    d.head(
        "Bills & demo",
        "100 simulated homes    /    July to December 2018",
        f"The bill cap leaves at least ${-upper.max_margin_usd:,.2f} uncovered",
        f"Each monthly energy bill is capped at 102% of the flat bill, using a reference of {100 * upper.flat_rate:.4f} cents per kWh.",
    )
    d.text(37, 179, "LOWER BOUND ON ENERGY COST", 15, BLUE, True)
    d.lines(
        37,
        218,
        [
            "Move all laundry and dishwashing to the",
            "cheapest hour of each day with perfect foresight.",
        ],
        17,
        26,
        w=407,
    )
    for i, (label, value) in enumerate(
        [
            ("Minimum energy cost", upper.min_cost_usd),
            ("Maximum payments", upper.max_receipts_usd),
            ("Minimum shortfall", -upper.max_margin_usd),
        ]
    ):
        y = 304 + 48 * i
        d.text(37, y, label, 18, RED if i == 2 else INK, i == 2, w=218)
        d.text(
            258,
            y - 2,
            f"${value:,.2f}",
            20,
            RED if i == 2 else NAVY,
            True,
            w=160,
            align="right",
        )
        if i < 2:
            d.line(37, y + 34, 418, y + 34)
    d.line(453, 170, 453, 449)
    d.text(483, 175, "LIVE DEMO    /    NYC MARKET", 15, BLUE, True)
    d.rect(482, 202, 442, 249.5, LINE, "Demo frame")
    d.photo(
        ROOT / "presentation/demo/market-2026.png",
        483,
        203,
        440,
        247.5,
        "NYC market replay through November 30, 2026. Open Order & tariff for the 2018 household comparison.",
    )
    d.foot(
        f"Under the peak penalty, {peak.paying_more:.0f} of {peak.months:.0f} bills rose after credits. The supplier still lost ${-peak.margin_usd:,.2f}."
    )


def main():
    deck = Deck()
    for part in (
        cover,
        sources,
        gates,
        accuracy,
        system,
        benchmarks,
        purchase,
        rates,
        heating,
        protection,
    ):
        part(deck)
    deck.save()


if __name__ == "__main__":
    main()
