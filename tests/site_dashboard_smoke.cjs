const { chromium } = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser=await chromium.launch({headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[],requests=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>requests.push(r.url()));
    await page.goto('http://127.0.0.1:8080/',{waitUntil:'domcontentloaded'});
    await page.locator('#page-dashboard.is-active').waitFor();
    await page.waitForFunction(()=>document.querySelectorAll('#dashOffense .dashboard-leader').length===5);
    await page.waitForFunction(()=>document.querySelectorAll('#dashGameCards .game-card').length>0);
    assert.equal(await page.locator('#dashDefense .dashboard-leader').count(),5);
    assert.equal(await page.locator('#dashSummary .summary-card').count(),4);
    assert.equal(await page.locator('#page-special, [data-route="special"]').count(),0);
    await page.waitForFunction(()=>document.querySelectorAll('#dashGameCards .qb-portrait img').length===32);
    assert.equal(await page.locator('#dashGameCards .team-logo img').count(),32);
    assert.equal(await page.locator('#dashGameCards .qb-portrait img').count(),32);
    assert.ok(await page.locator('#dashGameCards .game-team-name small').first().innerText().then(v=>v.includes('QB candidate')));
    // Simulate image failure separately: names and scores must stay visible.
    const img=page.locator('#dashGameCards .team-logo img').first();
    await img.evaluate(el=>el.dispatchEvent(new Event('error')));
    assert.ok(await img.evaluate(el=>el.hidden));
    assert.ok(await img.evaluate(el=>!el.nextElementSibling.hidden));
    const compare=page.locator('#dashGameCards [data-compare-away]').first();
    const away=await compare.getAttribute('data-compare-away'),home=await compare.getAttribute('data-compare-home');
    await compare.click();
    await page.locator('#page-matchup.is-active').waitFor();
    assert.equal(await page.locator('#matchupTeamA').inputValue(),away);
    assert.equal(await page.locator('#matchupTeamB').inputValue(),home);
    await page.locator('#matchupResults .matchup-panel').first().waitFor();
    for(const route of ['week','stats','matchup','fantasy','props','history','model','dashboard']){
      await page.locator('.site-nav [data-route="'+route+'"]').click();
      await page.locator('#page-'+route+'.is-active').waitFor();
      assert.equal(await page.locator('.page.is-active').count(),1);
    }
    await page.setViewportSize({width:390,height:844});
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth+2),'Mobile dashboard overflow');
    await page.screenshot({path:'dashboard-mobile.png',fullPage:true});
    await page.setViewportSize({width:1440,height:900});
    await page.screenshot({path:'dashboard-desktop.png',fullPage:true});
    assert.deepEqual(errors,[]);
    assert.ok(!requests.some(u=>u.includes('week15_special_teams.json')));
    const missing=await browser.newPage();
    await missing.route('**/outputs/team_game_forecasts.json',r=>r.fulfill({status:404,body:'missing'}));
    await missing.goto('http://127.0.0.1:8080/');
    await missing.waitForFunction(()=>document.querySelector('#dashHealth').textContent.includes('Dedicated team forecast unavailable'));
    await missing.waitForFunction(()=>document.querySelectorAll('#dashGameCards .game-card').length>0);
    console.log('PRIME_TEAM_DASHBOARD_SMOKE_OK');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
