"""End-to-end smoke test against the actual static Vercel build."""
import json, threading
from pathlib import Path
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from playwright.sync_api import sync_playwright,expect
def main():
    root=Path("dist")
    m=json.loads((root/"research-preview/data/manifest.json").read_text())
    srv=ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=str(root)))
    threading.Thread(target=srv.serve_forever,daemon=True).start()
    url=f"http://127.0.0.1:{srv.server_port}/"
    errs=[]
    try:
        with sync_playwright() as p:
            b=p.chromium.launch()
            page=b.new_page(viewport={"width":1440,"height":900})
            page.on("pageerror",lambda e:errs.append(str(e)))
            page.goto(url+"#dashboard")
            expect(page.get_by_role("heading",name="Football intelligence")).to_be_visible()
            expect(page.locator(".game-card")).to_have_count(4)
            expect(page.locator(".kpi-value").nth(1)).to_have_text("160,000")
            page.screenshot(path="overview.png",full_page=True)
            page.locator('[data-nav="week"]').click()
            expect(page.locator(".game-card")).to_have_count(m["games"])
            page.get_by_label("Team",exact=True).select_option("SF")
            expect(page.locator(".game-card")).to_have_count(1)
            page.locator(".game-card").first.click()
            expect(page.locator(".hero-score")).to_have_count(2)
            expect(page.locator("h1")).to_have_text("49ers at Chargers")
            page.get_by_label("Choose matchup").select_option("2026_15_DET_MIN")
            expect(page.locator("h1")).to_have_text("Lions at Vikings")
            page.locator(".name-btn").first.click()
            expect(page.locator("#player-dialog")).to_be_visible()
            expect(page.locator("#player-detail .statgrid")).to_be_visible()
            page.locator("#close-dialog").click()
            page.screenshot(path="matchup.png",full_page=True)
            page.locator('[data-nav="fantasy"]').click()
            expect(page.locator("h1")).to_have_text("Weekly player projections")
            page.get_by_label("Prior-active only").uncheck()
            expect(page.locator(".table-footer")).to_contain_text("of 525 players")
            page.get_by_label("Player search").fill("Justin Herbert")
            expect(page.locator("tbody tr")).to_have_count(1)
            expect(page.locator("tbody")).to_contain_text("Justin Herbert")
            page.get_by_label("Player search").fill("zzz-no-player")
            expect(page.locator("tbody")).to_contain_text("No matching players")
            page.get_by_label("Player search").fill("")
            page.get_by_label("Position").select_option("QB")
            expect(page.locator(".table-footer")).to_contain_text("of 69 players")
            page.get_by_role("button",name="Next",exact=True).click()
            expect(page.locator(".table-footer")).to_contain_text("31–60")
            page.screenshot(path="fantasy.png",full_page=True)
            page.locator('[data-nav="model"]').click()
            expect(page.locator("h1")).to_have_text("Model methodology")
            for g in m["matchups"]:
                page.goto(url+"#matchup/"+g["game_id"])
                expect(page.locator(".hero-score")).to_have_count(2)
                expect(page.locator(".hero-prob")).to_contain_text(g["home_team"])
            mobile=b.new_page(viewport={"width":390,"height":844},is_mobile=True,has_touch=True)
            mobile.on("pageerror",lambda e:errs.append(str(e)))
            for route in ("dashboard","week","matchup/2026_15_SF_LAC","fantasy","model"):
                mobile.goto(url+"#"+route)
                expect(mobile.locator("#app")).to_be_visible()
                assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth"),route+" viewport overflow"
            mobile.goto(url+"#dashboard")
            expect(mobile.locator(".game-card")).to_have_count(4)
            mobile.screenshot(path="mobile.png",full_page=True)
            b.close()
        if errs:raise AssertionError(errs)
        print("PRIME_V2_TEST",json.dumps({"games":m["games"],"players":m["players"],"routes":5,"desktop":"pass","mobile":"pass","errors":len(errs)}),flush=True)
    finally:srv.shutdown()
if __name__=="__main__":main()
