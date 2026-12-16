const { chromium } = require('playwright');
const assert = require('node:assert/strict');
(async () => {
  const browser=await chromium.launch({headless:true});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto('http://127.0.0.1:8080/',{waitUntil:'domcontentloaded'});
    await page.locator('#page-dashboard.is-active').waitFor();
    await page.waitForFunction(()=>document.querySelectorAll('#dashKickers .dashboard-leader').length===5);
    await page.waitForFunction(()=>document.querySelectorAll('#dashOffense .dashboard-leader').length===5);
    assert.equal(await page.locator('#dashDefenses .dashboard-leader').count(),5);
    assert.equal(await page.locator('#dashSummary .summary-card').count(),4);
    await page.locator('.site-nav [data-route="special"]').click();
    await page.locator('#page-special.is-active').waitFor();
    assert.equal(await page.locator('#specialBody tr').count(),32);
    assert.match(await page.locator('#specialNotice').innerText(),/Frozen research snapshot/);
    await page.locator('#specialPosition').selectOption('defenses');
    assert.equal(await page.locator('#specialBody tr').count(),32);
    await page.locator('#specialSearch').fill('SEA');
    assert.ok(await page.locator('#specialBody tr').count()>0);
    assert.ok(await page.locator('#specialBody tr').count()<32);
    await page.locator('#specialSearch').fill('no-such-team');
    assert.equal(await page.locator('#specialBody tr').count(),0);
    await page.locator('#specialEmpty').waitFor({state:'visible'});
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
    const missing=await browser.newPage();
    await missing.route('**/outputs/research/week15_special_teams.json',r=>r.fulfill({status:404,body:'missing'}));
    await missing.goto('http://127.0.0.1:8080/#special');
    await missing.waitForFunction(()=>document.querySelector('#specialNotice').textContent.includes('No valid research snapshot'));
    assert.equal(await missing.locator('#specialBody tr').count(),0);
    console.log('PRIME_SITE_SMOKE_OK');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exit(1);});
