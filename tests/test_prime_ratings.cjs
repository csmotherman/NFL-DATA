const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {parseRatings,sortedRatings}=require('../prime-ratings.js');
const csv=fs.readFileSync(require('node:path').join(__dirname,'../outputs/team_stats.csv'),'utf8');
test('published data contains all NFL teams and internally consistent ratings',()=>{
 const {ratings,baseline}=parseRatings(csv);
 assert.equal(ratings.length,32);
 assert.equal(new Set(ratings.map(r=>r.team)).size,32);
 assert.ok(Number.isFinite(baseline.play));
 for(const r of ratings)assert.ok(Math.abs(r.overall-r.offense-r.defense)<1e-10);
 for(const metric of ['overall','offense','defense','passOff','rushOff','passDef','rushDef']){
  assert.equal(new Set(ratings.map(r=>r[metric+'Rank'])).size,32);
  assert.equal(sortedRatings(ratings,metric)[0][metric+'Rank'],1);
  assert.equal(sortedRatings(ratings,metric,'asc')[0][metric+'Rank'],32);
 }
 const lines=csv.trim().split(/\r?\n/),headers=lines[0].split(',');
 const raw=lines.slice(1).map(s=>Object.fromEntries(s.split(',').map((v,i)=>[headers[i],v])));
 const bestDefense=raw.sort((a,b)=>Number(a.adj_def_epa_per_play_allowed)-Number(b.adj_def_epa_per_play_allowed))[0].team;
 assert.equal(sortedRatings(ratings,'defense')[0].team,bestDefense);
 assert.equal(sortedRatings(ratings,'overall','desc','detroit')[0].team,'DET');
 assert.equal(sortedRatings(ratings,'overall','desc','','NFC').length,16);
 assert.equal(sortedRatings(ratings,'overall','desc','','AFC').length,16);
 assert.ok(Math.abs(ratings.reduce((sum,r)=>sum+r.overall,0)/32)<1e-8);
});
test('rejects incomplete, duplicate, nonnumeric and mixed-season rows',()=>{
 const lines=csv.trim().split(/\r?\n/);
 assert.throws(()=>parseRatings(lines.slice(0,-1).join('\n')),/Incomplete/);
 assert.throws(()=>parseRatings([...lines.slice(0,-1),lines[1]].join('\n')),/Incomplete/);
 let bad=lines[1].split(',');
 bad[lines[0].split(',').indexOf('adj_off_epa_per_play')]='';
 assert.throws(()=>parseRatings([lines[0],bad.join(','),...lines.slice(2)].join('\n')),/Missing rating/);
 let mixed=lines[1].split(',');mixed[0]=String(Number(mixed[0])-1);
 assert.throws(()=>parseRatings([lines[0],mixed.join(','),...lines.slice(2)].join('\n')),/mixed-season/);
});

test('deployed page loads the ratings script and navigation',()=>{
 const root=require('node:path').join(__dirname,'..');
 const html=fs.readFileSync(root+'/index.html','utf8');
 const script=fs.readFileSync(root+'/prime-v2.js','utf8');
 const config=JSON.parse(fs.readFileSync(root+'/vercel.json','utf8'));
 assert.ok(html.includes('href="#ratings" data-nav="ratings"'));
 assert.ok(html.indexOf('src="prime-ratings.js"')<html.indexOf('src="prime-v2.js"'));
 assert.ok(config.buildCommand.includes('prime-ratings.js'));
 assert.ok(script.indexOf('if(r==="ratings"){')<script.indexOf('if(!state.manifest){'));
 assert.ok(script.includes('window.PrimeRatings.mount'));
});

test('actual historical data reconciles every week and preserves separate modes',()=>{
 const {parseHistory}=require('../prime-ratings.js');
 const data=JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../outputs/team_ratings_history.json'),'utf8'));
 const h=parseHistory(data);
 assert.equal(h.weeks[0].week,1);
 assert.ok(h.weeks.length>=1);
 assert.equal(h.weeks[0].cumulativeGames,h.weeks[0].ratedGames);
 assert.equal(h.weeks[0].weeklyOpponentAdjusted,false);
 for(const w of h.weeks){
  assert.equal(w.cumulative.length,32);
  assert.equal(w.weekly.length,32);
  assert.equal(w.weekly.filter(r=>r.games===1).length,2*w.ratedGames);
  assert.equal(w.cumulative.reduce((n,r)=>n+r.games,0),2*w.cumulativeGames);
  for(const r of w.weekly.filter(x=>x.games===0)){
   assert.equal(r.overallRank,null);
   assert.equal(r.overall,undefined);
  }
  const active=w.weekly.filter(r=>r.games===1);
  assert.equal(sortedRatings(w.weekly,'defense')[0].defenseRank,1);
  assert.equal(sortedRatings(w.weekly,'defense','asc')[0].defenseRank,active.length);
 }
 if(h.weeks.length>=5)assert.notEqual(h.weeks[4].cumulative.find(r=>r.team==='DET').overall,h.weeks[0].cumulative.find(r=>r.team==='DET').overall);
});
test('history rejects incorrect counts, fabricated unplayed ratings, score mismatches and mixed coverage',()=>{
 const {parseHistory}=require('../prime-ratings.js');
 const read=()=>JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../outputs/team_ratings_history.json'),'utf8'));
 let d=read();d.weeks[0].ratedGames--;assert.throws(()=>parseHistory(d),/coverage|reconcile/);
 d=read();d.weeks[0].weekly.find(r=>r.games===1).pointsFor++;assert.throws(()=>parseHistory(d),/reconcile/);
 d=read();const w=d.weeks.find(w=>w.weekly.some(r=>r.games===0));if(w){w.weekly.find(r=>r.games===0).overall=0;
 assert.throws(()=>parseHistory(d),/Unplayed/);}
});

test('range data reconciles real selected games and rejects invalid ranges',()=>{
 const {parseHistory}=require('../prime-ratings.js');
 const read=()=>JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../outputs/team_ratings_history.json'),'utf8'));
 const h=parseHistory(read());
 assert.equal(h.ranges.length,h.weeks.length*(h.weeks.length+1)/2);
 for(const r of h.ranges){
  for(const team of r.ratings){
   assert.equal(team.games,h.weeks.slice(r.startWeek-1,r.endWeek).reduce((n,w)=>n+w.weekly.find(x=>x.team===team.team).games,0));
   if(!team.games)assert.equal(team.overallRank,null);
  }
  if(r.startWeek===1)assert.deepEqual(r.ratings,h.weeks[r.endWeek-1].cumulative);
 }
 let d=read();d.ranges[0].ratedGames++;assert.throws(()=>parseHistory(d),/coverage/);
 d=read();d.ranges[0].ratings[0].games++;assert.throws(()=>parseHistory(d),/games/);
 d=read();d.ranges[0].startWeek=0;assert.throws(()=>parseHistory(d),/range/);
 d=read();d.ranges.pop();assert.throws(()=>parseHistory(d),/unavailable/);
});
