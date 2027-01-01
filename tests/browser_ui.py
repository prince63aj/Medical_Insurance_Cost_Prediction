"""Optional local end-to-end test. Requires Playwright and Edge."""
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parents[1]
server = subprocess.Popen([sys.executable, "serve_ui.py"], cwd=root,
                          stdout=subprocess.PIPE, text=True)
try:
    url = server.stdout.readline().strip().split()[-1]
    assert url.startswith("http://127.0.0.1:8100/#login=")
    for _ in range(80):
        if server.poll() is not None:
            raise RuntimeError("Could not start the local server")
        try:
            urllib.request.urlopen(url.split("#")[0]+"health/ready", timeout=1)
            break
        except OSError:
            time.sleep(.2)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport=dict(width=1440, height=960),device_scale_factor=.75)
        page.set_default_timeout(10000)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(url)
        page.get_by_text("$6,390.30", exact=True).wait_for()
        assert "#login" not in page.url
        assert page.locator(".row").count()==6
        for width, name in [(1440,"desktop"),(390,"mobile")]:
            page.set_viewport_size({"width":width,"height":940})
            assert page.evaluate("document.body.scrollWidth <= innerWidth")
            if "--screenshots" in sys.argv:
                page.wait_for_timeout(650)
                page.locator("body").screenshot(path=str(root/"docs"/("react-"+name+".png")))
        with page.expect_download() as download:
            page.get_by_text("Download PDF").click()
        assert download.value.path().read_bytes().startswith(b"%PDF-")
        page.get_by_text("Compare",exact=True).click()
        page.locator(".amount").last.get_by_text("Calculating").wait_for(state="hidden")
        page.get_by_text("Copy original").click()
        page.get_by_text("$0.00",exact=True).wait_for()
        page.get_by_text("Insights",exact=True).click()
        page.get_by_text("1,337",exact=True).wait_for()
        page.get_by_label("Region filter").select_option("northwest")
        page.get_by_text("Models",exact=True).click()
        page.locator("tbody tr").first.wait_for()
        assert page.locator("tbody tr").count()==4
        page.wait_for_timeout(800)
        page.reload(wait_until="domcontentloaded")
        page.get_by_text("$6,390.30", exact=True).wait_for()
        assert not errors, errors
        browser.close()
        print("React browser checks passed")
finally:
    server.terminate()
    server.wait()
