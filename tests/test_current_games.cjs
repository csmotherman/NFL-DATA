const test=require('node:test'),assert=require('node:assert/strict'),fs=require('node:fs');
const {parseForecast}=require('../prime-games.js');
const read=()=>JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../outputs/team_game_forecasts.json'),'utf8'));
test('current games consume a consistent published forecast slate',()=>{
 const data=parseForecast(read());
 const report=JSON.parse(fs.readFileSync(require('node:path').join(__dirname,'../outputs/model_report.json'),'utf8'));
 assert.equal(data.week,report.target_week);assert.equal(data.season,report.current_season);
 assert.equal(new Set(data.games.map(g=>g.game_id)).size,data.games.length);
 assert.ok(data.games.every(g=>g.week===data.week));
});
test('current games reject stale/mixed weeks and fabricated or duplicate scores',()=>{
 let data=read();data.games[0].week--;assert.throws(()=>parseForecast(data),/Mixed/);
 data=read();data.games.push(data.games[0]);assert.throws(()=>parseForecast(data),/duplicate/);
 data=read();data.games[0].model_total+=1;assert.throws(()=>parseForecast(data),/score/);
 data=read();data.games[0].model_home_score=null;assert.throws(()=>parseForecast(data),/score/);
 data=read();data.games[0].game_id='old';assert.throws(()=>parseForecast(data),/Mixed/);
});
