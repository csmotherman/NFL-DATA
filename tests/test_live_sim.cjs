"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path");
const {compile,simulate,simulateRaw,stateKeys}=require("../prime-live-sim.js");
function validate(r){
    assert.equal(r.scope,"regulation_only");assert(r.events.length>=4);
    let score=[0,0],last=null,halfEnd=0;const players=[new Map(),new Map()];
    for(let i=0;i<r.events.length;i++){
        const e=r.events[i];assert.equal(e.index,i);assert.deepEqual(e.score_before,score);
        assert(e.clock_after>=0&&e.clock_after<=e.clock_before&&e.clock_before<=1800);
        assert(e.down>=1&&e.down<=4&&e.distance>=1&&e.distance<=e.field&&e.field<=99);
        assert(e.score_after.every((v,s)=>Number.isInteger(v)&&v>=score[s]));
        if(e.kind==="transition"){
            assert(last&&e.half===last.half);
            assert.equal(e.clock_before,last.clock_after);
            assert.deepEqual([e.side,e.down,e.distance,e.field],last.kind==="opening"?[last.side,last.down,last.distance,last.field]:[last.next_side,last.next_down,last.next_distance,last.next_field]);
            if(e.yards!==null&&["dropback","rush","kneel"].includes(e.action)&&([0,1,3,4].includes(e.event)||e.action==="kneel"))assert(e.field-e.yards>=0&&e.field-e.yards<=100);
            if(e.half_end){assert.equal(e.clock_after,0);halfEnd++;if(e.half===1)assert.deepEqual(e.score_after,r.halftime)}
        }
        for(const c of e.credits){assert([0,1].includes(c.side));assert(Number.isInteger(c.value));const m=players[c.side];m.set(c.stat,(m.get(c.stat)||0)+c.value)}
        score=e.score_after;last=e;
    }
    assert.equal(halfEnd,2);assert.equal(last.half,2);assert.equal(last.clock_after,0);assert.deepEqual(score,r.final_score);
    for(const m of players){for(const [a,b] of [["completions","receptions"],["passing_yards","receiving_yards"],["passing_tds","receiving_tds"]])assert.equal(m.get(a)||0,m.get(b)||0)}
}
function fixture(){
    const roles={};for(const k of ["attempts","passing_tds","completed_pass","carries","rushing_tds","targets","receiving_tds","caught_target"])roles[k]={indices:[0],p:[1]};
    const rows=[];
    for(let half=1;half<=2;half++)for(const td of [0,1]){
        // 1st/10 from own 25, final play of half. TD mark has adjusted gain.
        const k=stateKeys(1,10,75,0,10,half,3,3);
        const vals=[1,td?75:3,td?7:0,0,10,1,1,0,0,1,0,1,0,0,0,0,0,0,0,0];
        rows.push([...k,half-1,10,...vals,0,td,0,0,1]);
    }
    return {model:compile({schema:"prime-snap-kernel-v1",rows,openers:[[[1,1,10,75,10,3,3,0,0],[0,1,10,75,10,3,3,0,0]]]}),game:{game_id:"TEST",home_team:"H",away_team:"A",forecast_generated_at:"2026-01-01",clubs:[0,1],player_maps:[{players:[{id:"h",name:"Home"}],roles},{players:[{id:"a",name:"Away"}],roles}]}};
}
const {model,game}=fixture(),scores=new Set();
for(let seed=1;seed<=40;seed++){const r=simulate(model,game,seed);validate(r);assert.deepEqual(r,simulate(model,game,seed));scores.add(JSON.stringify(r.final_score))}
assert(scores.size>1,"Different seeds must generate different outcomes");
console.log("Synthetic seed, clock, score, actor and geometry tests passed");
if(process.argv[2]){
    const dir=process.argv[2],m=JSON.parse(fs.readFileSync(path.join(dir,"manifest.json"),"utf8")),models=new Map();
    const res=[];let calibrationError=0,calibrationValues=0;
    for(const g of Object.values(m.games)){
        if(!models.has(g.fold))models.set(g.fold,compile(JSON.parse(fs.readFileSync(path.join(dir,g.fold),"utf8"))));
        const kernel=models.get(g.fold),unique=new Set(),finals=new Set(),sums=[0,0],N=256;
        let playcount=0,retries=0;
        for(let seed=1;seed<=N;seed++){
            const r=simulateRaw(kernel,g,seed);validate(r);unique.add(JSON.stringify(r.events.map(x=>[x.side,x.field,x.down,x.distance,x.clock_before,x.action,x.yards,x.score_after])));finals.add(r.final_score.join("-"));
            for(let i=0;i<2;i++)sums[i]+=r.final_score[i];playcount+=r.events.length;retries+=r.path_attempts-1;
        }
        assert.equal(unique.size,N,"Repeated play sequence");assert(finals.size>20,"Insufficient score variation");
        const mean=sums.map(x=>x/N),ref=g.raw_reference;
        for(let i=0;i<2;i++)assert(Math.abs(mean[i]-ref.score_mean[i])<Math.max(5,5*ref.score_sd[i]/Math.sqrt(N)),g.game_id+" fresh engine score drift "+mean+" vs "+ref.score_mean);
        const M=96,cs=[0,0];let cWins=0;const csig=new Set();
        for(let seed=10001;seed<10001+M;seed++){
            const r=simulate(kernel,g,seed);validate(r);
            assert.equal(r.candidate_paths,g.calibration.candidate_count);
            csig.add(JSON.stringify(r.events.map(x=>[x.side,x.field,x.down,x.distance,x.clock_before,x.action,x.yards,x.score_after])));
            for(let i=0;i<2;i++)cs[i]+=r.final_score[i];
            cWins+=r.final_score[0]>r.final_score[1];
        }
        assert.equal(csig.size,M);
        const cm=cs.map(x=>x/M),target=ref.score_weighted_mean;
        for(let i=0;i<2;i++){const e=Math.abs(cm[i]-target[i]);assert(e<5,g.game_id+" calibrated mean drift "+cm+" vs "+target);calibrationError+=e;calibrationValues++}
        assert(Math.abs(cWins/M-g.calibration.target_home_win)<.22,g.game_id+" calibrated winner drift");
        res.push({game:g.game_id,unique:unique.size,distinct_scores:finals.size,playcount,retries,mean,archived_raw_mean:ref.score_mean,calibrated_paths:M,calibrated_mean:cm,weighted_forecast:target,calibrated_home_win:cWins/M,target_home_win:g.calibration.target_home_win});
    }
    assert(calibrationError/calibrationValues<2,"Aggregate calibrated score error too large");console.log("LIVE_SIM_ALL_MATCHUPS_PASS",JSON.stringify(res),"mean_calibrated_score_error",calibrationError/calibrationValues);
}
