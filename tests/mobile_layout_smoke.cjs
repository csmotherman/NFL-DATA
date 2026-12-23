/* Run with Playwright installed; tests the actual static site at phone/tablet/desktop widths. */
const {chromium}=require('playwright');
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),http=require('node:http');
(async()=>{
 const root=path.resolve(__dirname,'..');
 const server=http.createServer((req,res)=>{
  try{
   const file=path.join(root,decodeURIComponent(req.url.split('?')[0]==='/'?'/index.html':req.url.split('?')[0]));
   res.setHeader('Content-Type',file.endsWith('.js')?'text/javascript':file.endsWith('.css')?'text/css':file.endsWith('.json')?'application/json':file.endsWith('.png')?'image/png':'text/html');
   res.end(fs.readFileSync(file));
  }catch{res.statusCode=404;res.end();}
 });
 await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve));
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--disable-dev-shm-usage']});
 const base=process.env.TEST_URL||`http://127.0.0.1:${server.address().port}/`;
 const errors=[],results=[];
 const artifactDir=process.env.MOBILE_SCREENSHOT_DIR;
 if(artifactDir)fs.mkdirSync(artifactDir,{recursive:true});
 try{
  for(const width of [320,360,390,430,768,1440]){
   const page=await browser.newPage({viewport:{width,height:900},isMobile:width<768,hasTouch:width<768});
   page.on('pageerror',e=>errors.push(e.message));
   await page.route('https://a.espncdn.com/**',r=>r.abort());
   for(const route of ['dashboard','week','ratings','matchup','fantasy','model']){
    await page.goto(base+'#'+route);
    await page.locator('#app h1').waitFor();
    if(route==='ratings')await page.locator('.ratings-table tbody tr').first().waitFor();
    if(route==='fantasy')await page.locator('.fantasy-table tbody tr').first().waitFor();
    await page.waitForFunction(()=>[...document.querySelectorAll('.team-logo img')].filter(img=>{
      const r=img.getBoundingClientRect();return r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth;
    }).every(img=>img.complete&&img.naturalWidth>0&&img.classList.contains('loaded')));
    const metrics=await page.evaluate(()=>({
     viewport:innerWidth,scroll:document.documentElement.scrollWidth,
     clipped:[...document.querySelectorAll('.game-card,.kpi,.hero-team,.ratings-period label,.ratings-leader,.page-head,.filters label')].filter(e=>e.scrollWidth>e.clientWidth+1).map(e=>e.className),
     controls:[...document.querySelectorAll('select,input:not([type=checkbox])')].map(e=>({height:e.getBoundingClientRect().height,font:parseFloat(getComputedStyle(e).fontSize)}))
    }));
    assert.equal(metrics.viewport,width,`${width}/${route}: layout expanded the phone viewport`);
    assert.ok(metrics.scroll<=width+1,`${width}/${route}: horizontal page overflow`);
    assert.deepEqual(metrics.clipped,[],`${width}/${route}: clipped content`);
    if(width<=650){
     for(const c of metrics.controls){assert.ok(c.height>=44,`${width}/${route}: control too short`);assert.ok(c.font>=16,`${width}/${route}: iOS input zoom risk`);}
     assert.ok((await page.locator('.top').boundingBox()).height<=80,'Collapsed mobile header is too tall');
     const menu=page.getByRole('button',{name:'Open navigation menu',exact:true});
     await menu.click();assert.equal(await page.locator('#primary-nav a:visible').count(),6);
     await page.locator('#nav-toggle').press('Escape');assert.equal(await page.locator('#primary-nav a:visible').count(),0);
    }
    if(route==='ratings'&&width<=650){
     const boxes=await page.locator('.ratings-period select').evaluateAll(es=>es.map(e=>({top:e.getBoundingClientRect().top,width:e.getBoundingClientRect().width})));
     assert.ok(Math.abs(boxes[0].top-boxes[1].top)<2,'Week boundaries must share one row');
     await page.getByLabel('Through week',{exact:true}).selectOption('10');
     await page.getByLabel('From week',{exact:true}).selectOption('6');
     assert.match(await page.locator('.ratings-heading h2').innerText(),/Weeks 6–10/);
     await page.getByLabel('Advanced splits').check();
     await page.locator('.ratings-wrap').evaluate(e=>e.scrollLeft=200);
     assert.ok(await page.locator('.ratings-table tbody tr').first().locator('td').nth(1).isVisible());
     assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
    }
    if(route==='fantasy'&&width<=650){
     await page.locator('.fantasy-wrap').evaluate(e=>e.scrollLeft=180);
     const pinned=await page.locator('.fantasy-wrap').evaluate(e=>({edge:e.getBoundingClientRect().left,player:e.querySelector('tbody tr td:nth-child(2)').getBoundingClientRect().left}));
     assert.ok(Math.abs(pinned.edge-pinned.player)<3,'Player name column must stay pinned while scrolling');
     await page.locator('.fantasy-table .name-btn').first().click();
     await page.locator('#player-dialog').waitFor({state:'visible'});
     const dialog=await page.locator('#player-dialog').evaluate(e=>({width:e.getBoundingClientRect().width,scroll:e.scrollWidth,client:e.clientWidth,height:e.getBoundingClientRect().height}));
     assert.ok(dialog.width<=width&&dialog.scroll<=dialog.client+1&&dialog.height<=900,'Player dialog must fit the phone');
     if(artifactDir&&width===390)await page.screenshot({path:path.join(artifactDir,'player-dialog-390.png')});
     await page.getByRole('button',{name:'Close player details',exact:true}).click();
    }
    if(artifactDir&&width===390)await page.screenshot({path:path.join(artifactDir,route+'-390.png')});
    results.push({width,route,result:'pass'});
   }
   if(width<=650){
    await page.getByRole('button',{name:'Open navigation menu',exact:true}).click();
    await page.getByRole('link',{name:'Games',exact:true}).click();
    await page.locator('.game-card').first().waitFor();
    assert.equal(await page.locator('#nav-toggle').getAttribute('aria-expanded'),'false');
    assert.equal(await page.locator('#nav-current').innerText(),'Games');
    await page.getByRole('button',{name:'Open navigation menu',exact:true}).click();
    await page.getByRole('link',{name:'Games',exact:true}).click();
    assert.equal(await page.locator('#nav-toggle').getAttribute('aria-expanded'),'false','Selecting the current page also closes the menu');
   }
   await page.close();
  }
  const assetPage=await browser.newPage();
  const teams='ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split(' ');
  for(const team of teams){
    const response=await assetPage.request.get(base+'assets/team-logos/'+team+'.png');
    assert.ok(response.ok(),team+' logo must be published');
    const bytes=await response.body();
    assert.equal(bytes.subarray(0,8).toString('hex'),'89504e470d0a1a0a',team+' must be a real PNG');
    assert.ok(bytes.readUInt32BE(16)>=100&&bytes.readUInt32BE(20)>=100,team+' logo is too small');
  }
  await assetPage.close();
  assert.deepEqual(errors,[]);
  console.log(JSON.stringify({result:'MOBILE_LAYOUT_OK',checks:results.length,widths:[320,360,390,430,768,1440],pages:6,teamLogos:32,errors}));
 }finally{await browser.close();server.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
