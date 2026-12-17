"""Browser smoke tests for the isolated shadow preview, using real pinned payloads."""
import json
import threading
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
from playwright.sync_api import sync_playwright,expect

def main():
    root=Path("reports/prime_matchup_preview")
    manifest=json.loads((root/"data/manifest.json").read_text())
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=str(root)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    url=f"http://127.0.0.1:{server.server_port}/"
    errors=[]
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch()
            page=browser.new_page(viewport={"width":1440,"height":900})
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto(url)
            expect(page.locator("#content")).to_be_visible(timeout=15000)
            expect(page.locator("#game option")).to_have_count(len(manifest["matchups"]))
            rows=0
            for g in manifest["matchups"]:
                data=json.loads((root/"data"/g["file"]).read_text())
                page.locator("#game").select_option(g["game_id"])
                expect(page.locator("#content")).to_be_visible()
                expect(page.locator("#score .team-name").first).to_have_text(g["away_team"])
                expect(page.locator("#score .team-name").last).to_have_text(g["home_team"])
                expect(page.locator("#players tr")).to_have_count(len(data["fantasy"]))
                rows+=len(data["fantasy"])
                page.locator("#position").select_option("QB")
                expect(page.locator("#players tr")).to_have_count(sum(x["position"]=="QB" for x in data["fantasy"]))
                page.locator("#players button").first.click()
                expect(page.locator("#detail")).to_be_visible()
                expect(page.locator("#detail .statgrid div").first).to_be_visible()
                page.locator("#position").select_option("")
                page.locator("#search").fill("no-such-player-zzzz")
                expect(page.locator("#players")).to_contain_text("No matching players")
                page.locator("#search").fill("")
                expect(page.locator("#players tr")).to_have_count(len(data["fantasy"]))
            page.screenshot(path=str(root/"desktop.png"),full_page=True)
            mobile=browser.new_page(viewport={"width":390,"height":844},is_mobile=True,has_touch=True)
            mobile.on("pageerror",lambda e:errors.append(str(e)))
            mobile.goto(url);expect(mobile.locator("#content")).to_be_visible()
            assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth"),"Mobile page overflows viewport"
            mobile.locator("#team").select_option(manifest["matchups"][0]["home_team"])
            expect(mobile.locator("#players button").first).to_be_visible()
            mobile.locator("#players button").first.click()
            expect(mobile.locator("#detail")).to_be_visible()
            mobile.screenshot(path=str(root/"mobile.png"),full_page=True)
            browser.close()
            if errors:raise AssertionError(errors)
            print("PREVIEW_BROWSER_TEST",json.dumps({"games":len(manifest["matchups"]),"player_rows":rows,"desktop":"passed","mobile":"passed","browser_errors":len(errors),"publication_allowed":False}),flush=True)
    finally:server.shutdown()

if __name__=="__main__":main()
