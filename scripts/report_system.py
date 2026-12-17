"""Draw the print architecture figure and optionally capture both running offline applications."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report/figures"


def architecture():
    plt.rcParams.update({"pdf.fonttype":42, "font.family":"DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.1, 2.08))
    fig.subplots_adjust(0.002, 0.004, 0.998, 0.995)
    ax.set(xlim=(0, 4), ylim=(0, 2))
    ax.axis("off")
    width, height = 0.90, 0.77
    boxes = [
        (0, 1, "1   Source registry", "Load and weather files\nDay-ahead and RT prices\nSHA-256, issue, revision"),
        (1, 1, "2   Hourly panel", "UTC keys, local dates\nParquet by month\nArrow and Spark SQL"),
        (2, 1, "3   Order at 04:00", "Only released records\nWeekly refit in Python\nLock hourly quantities"),
        (3, 1, "4   Rates at 16:00", "Add cleared DA prices\nScreen candidate rates\nLock household offers"),
        (3, 0, "5   Delivery", "Replay jobs or HVAC\nLog real-time deviations\nCheck kWh and limits"),
        (2, 0, "6   Settlement", "Sum signed deviations\nCap each monthly bill\nReconcile all credits"),
        (1, 0, "7   Revision journal", "SQLite checkpoints\nRDF links to prior bills\nSPARQL audit queries"),
        (0, 0, "8   Local replay", "Offline D3 application\nStored order contrasts\nHourly and daily CSVs"),
    ]
    labels = []
    for col, row, title, details in boxes:
        x, y = col+0.05, row+0.12
        ax.add_patch(FancyBboxPatch((x,y),width,height,boxstyle="round,pad=0.01,rounding_size=0.007",
                                    linewidth=.75,edgecolor="#718396",facecolor="#edf3f8" if row else "#fcfcfb"))
        heading = ax.text(x+.045,y+.59,title,fontsize=8.15,ha="left",va="center",weight="bold",color="#124567")
        body = ax.text(x+.045,y+.30,details,fontsize=7.05,ha="left",va="center",linespacing=1.26,color="#212e39")
        labels.append((ax.patches[-1], heading, body))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for box, *texts in labels:
        bounds = box.get_window_extent(renderer)
        for item in texts:
            region = item.get_window_extent(renderer)
            if not (bounds.contains(region.x0, region.y0) and bounds.contains(region.x1, region.y1)):
                raise ValueError(f"Architecture text outside its box: {item.get_text()}")
    for row, order in ((1,[0,1,2,3]),(0,[3,2,1,0])):
        for a,b in zip(order,order[1:]):
            left,right=(a+.96,b+.04) if b>a else (a+.04,b+.96)
            ax.add_patch(FancyArrowPatch((left,row+.51),(right,row+.51),arrowstyle="-|>",mutation_scale=8,
                                         color="#40566c",shrinkA=0,shrinkB=0))
    ax.add_patch(FancyArrowPatch((3.50,1.11),(3.50,.91),arrowstyle="-|>",mutation_scale=8,color="#40566c"))
    fig.savefig(FIG/"system-architecture.pdf", metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def capture(browser_path):
    from playwright.sync_api import expect, sync_playwright
    with sync_playwright() as api, api.chromium.launch(executable_path=browser_path) as browser:
        page=browser.new_page(viewport={"width":1080,"height":780}, device_scale_factor=1.3, offline=True, reduced_motion="reduce")
        page.goto((ROOT/"dashboard/demo.html").as_uri()+"#pricing")
        expect(page.locator("#pc-plot svg")).to_be_visible()
        page.evaluate("document.fonts.ready")
        page.locator("#pc-orders").screenshot(path=FIG/"pricing-application.png")
        page.locator("#pc-order-panel").screenshot(path=FIG/"pricing-detail.png")
        page.click("[data-compare=tariffs]")
        page.select_option("#pc-rate","peak")
        expect(page.locator("#pc-bill-panel #pc-incidence")).to_contain_text("401 higher")
        page.locator("#pc-bill-panel").screenshot(path=FIG/"bill-panel.png")
        page.locator("#pc-tariffs").screenshot(path=FIG/"bill-controls.png")
        page.click(".demo-nav a[href='#householdSection']")
        expect(page.locator("#content:not([hidden])")).to_be_visible()
        page.select_option("#weatherClass","mild")
        page.select_option("#day","2018-09-24")
        page.select_option("#policy","risk1_price")
        expect(page.locator("#pairTitle")).to_have_text("How does this design compare?")
        page.locator("#content .comparison").screenshot(path=FIG/"portfolio-comparison.png")
        page.locator(".charts article").first.screenshot(path=FIG/"portfolio-demand.png")
        page.goto((ROOT/"dashboard/lab.html").as_uri()+"#housing")
        expect(page.locator("#housingTable")).to_contain_text("8.11")
        page.locator("#housing .labgrid article").screenshot(path=FIG/"research-comparison.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true",help="Refresh print crops from the local D3 viewers.")
    parser.add_argument("--browser",help="Chromium executable for --capture.")
    args=parser.parse_args()
    architecture()
    if args.capture:
        capture(args.browser)
