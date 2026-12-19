/* Fresh state-conditioned PRIME simulations. Browser port of the audited
   regulation snap engine (ClockPools + replay_engine); no final-score target. */
(function(root){
"use strict";
const ACTIONS=["dropback","rush","punt","field_goal","kneel","spike"];
const STATS=["attempts","completions","passing_yards","passing_tds","passing_interceptions","carries","rushing_yards","rushing_tds","targets","receptions","receiving_yards","receiving_tds"];
const PARENT={attempts:"attempts",passing_tds:"attempts",completed_pass:"attempts",carries:"carries",rushing_tds:"carries",targets:"targets",receiving_tds:"targets",caught_target:"targets"};
const CONC={attempts:8,carries:8,targets:24};
const bin=(n,limits)=>limits.reduce((s,x)=>s+(n>=x),0);
function stateKeys(d,t,f,m,c,h,ot,dt){
    const broad=(d-1)*2+h-1,clock=broad*8+bin(c,[6,16,31,61,121,301,901]);
    const urgent=clock*3+bin(m,[0,1]),context=urgent*5+bin(t,[3,6,10,16]);
    const field=context*8+bin(f,[6,11,21,41,61,81,96]),full=field*9+bin(m,[-14,-7,-3,0,1,4,8,15]);
    return [broad,clock,urgent,context,field,full,full*16+ot*4+dt];
}
function randomFor(seed){
    // Mulberry32, seeded per run using Web Crypto; deterministic for tests.
    let t=seed>>>0;
    return ()=>{t=(t+0x6D2B79F5)>>>0;let x=t;x=Math.imul(x^(x>>>15),x|1);x^=x+Math.imul(x^(x>>>7),x|61);return ((x^(x>>>14))>>>0)/4294967296};
}
let lastSeed=null;
function freshSeed(){let s;do{s=root.crypto.getRandomValues(new Uint32Array(1))[0]}while(s===lastSeed);lastSeed=s;return s}
function compile(data){
    if(data.schema!=="prime-snap-kernel-v1"||!data.rows?.length||!data.openers?.length)throw Error("Missing historical simulation kernel.");
    const indices=Array.from({length:8},()=>new Map());
    for(let i=0;i<data.rows.length;i++){
        const r=data.rows[i];if(r.length!==34)throw Error("Incompatible transition schema.");
        for(let col=0;col<8;col++){
            const key=col===7?r[5]*64+r[7]:r[col],m=indices[col];
            if(!m.has(key))m.set(key,[]);m.get(key).push(i);
        }
    }
    for(const m of indices)for(const v of m.values())v.sort((a,b)=>data.rows[a][8]-data.rows[b][8]);
    return {rows:data.rows,openers:data.openers,indices,fold:data.fold};
}
function sampleCell(model,level,key,clock,rng){
    const a=model.indices[level].get(key);if(!a)return [-1,0];
    let l=0,h=a.length;
    while(l<h){const mid=(l+h)>>>1;if(model.rows[a[mid]][8]<=clock)l=mid+1;else h=mid}
    return l?[a[Math.floor(rng()*l)],l]:[-1,0];
}
function draw(model,k,clock,club,rng){
    let picked=-1,level=-1;
    for(let i=0;i<7;i++){
        const [ix,n]=sampleCell(model,i,k[i],clock,rng);
        if(n>0&&(i===1||n>=12||level<0)){picked=ix;level=i}
    }
    if(level>=2&&level<6){const [ix,n]=sampleCell(model,7,k[5]*64+club,clock,rng);if(n&&rng()<n/(n+50))picked=ix}
    return picked<0?null:model.rows[picked];
}
function normal(rng){return Math.sqrt(-2*Math.log(Math.max(rng(),1e-15)))*Math.cos(2*Math.PI*rng())}
function gamma(a,rng){
    if(a<1)return gamma(a+1,rng)*Math.pow(Math.max(rng(),1e-15),1/a);
    const d=a-1/3,c=1/Math.sqrt(9*d);
    for(;;){const x=normal(rng),v0=1+c*x;if(v0<=0)continue;const v=v0*v0*v0,u=Math.max(rng(),1e-15);if(u<1-.0331*x*x*x*x||Math.log(u)<.5*x*x+d*(1-v+Math.log(v)))return d*v}
}
function normalize(p,fallback){const sum=p.reduce((a,b)=>a+b,0);return sum>1e-15?p.map(x=>x/sum):fallback.slice()}
function makeRoles(map,rng){
    const latent={};for(const [key,c] of Object.entries(CONC)){const p=map.roles[key].p;latent[key]=normalize(p.map(x=>x>0?gamma(Math.max(x*c,1e-8),rng):0),p)}
    const roles={};
    for(const [name,r] of Object.entries(map.roles)){
        const parent=PARENT[name],base=map.roles[parent].p;
        roles[name]={indices:r.indices,p:normalize(r.p.map((x,i)=>base[i]>0?x*latent[parent][i]/base[i]:0),r.p)};
    }
    return {players:map.players,roles};
}
function choose(map,role,rng){
    const {indices,p}=map.roles[role];let u=rng();
    for(let i=0;i<p.length;i++){u-=p[i];if(u<0&&p[i]>0)return map.players[indices[i]]}
    return map.players[indices[p.indexOf(Math.max(...p))]];
}
function clockLabel(half,c){const q=(half-1)*2+(c>900?1:2),s=c>900?c-900:c;return [q,String(Math.floor(s/60)).padStart(2,"0")+":"+String(s%60).padStart(2,"0")]}
function describe(e,teams){
    const team=teams[e.side],actor=stat=>e.credits.find(x=>x.stat===stat)?.name, y=e.yards;
    let msg, gain=y===null?"":" for "+y+" yards";
    if(e.kind==="opening")msg=team+" begins the half at the sampled opening possession.";
    else if(e.action==="punt")msg=team+" punts; next possession state sampled.";
    else if(e.action==="field_goal")msg=team+" field-goal attempt.";
    else if(e.action==="kneel")msg=(actor("carries")||team)+" kneels"+gain+".";
    else if(e.action==="spike")msg=(actor("attempts")||team)+" spikes the ball.";
    else if(e.event===1)msg=(actor("attempts")||team)+" completes a pass to "+(actor("targets")||"unassigned receiver")+gain+".";
    else if(e.event===2)msg=(actor("attempts")||team)+" throws incomplete"+(actor("targets")?" toward "+actor("targets"):"")+".";
    else if(e.event===5)msg=(actor("attempts")||team)+" throws an interception"+(actor("targets")?" targeting "+actor("targets"):"")+".";
    else if(e.event===3)msg=team+" quarterback is sacked"+gain+".";
    else if(e.event===0||e.event===4)msg=(actor("carries")||team)+" runs"+gain+".";
    else msg=team+" simulated transition; detailed action not modeled.";
    if(e.offensive_td&&[0,1,4].includes(e.event))msg+=" Touchdown.";
    if(e.fumble)msg+=" Lost-fumble mark.";
    const delta=e.score_after.map((v,i)=>v-e.score_before[i]);
    if(delta.some(Boolean))msg+=" Scoring bundle: "+delta.map((v,i)=>v?teams[i]+" +"+v:null).filter(Boolean).join(", ")+".";
    if(e.half_end)msg+=" End of half.";
    return msg;
}
function addCredits(e,map,rng){
    const side=e.side,event=e.event,y=e.yards??0,td=e.offensive_td;
    const pick=k=>choose(map,k,rng), add=(actor,stat,value=1)=>e.credits.push({side,actor:actor.id,name:actor.name,stat,value});
    const lose=actor=>{if(e.fumble)e.lost.push({side,actor:actor.id,value:1})};
    if(event===0||event===4){const p=pick(td?"rushing_tds":"carries");add(p,"carries");add(p,"rushing_yards",y);if(td)add(p,"rushing_tds");lose(p)}
    else if(event===1){const qb=pick(td?"passing_tds":"completed_pass"),r=pick(td?"receiving_tds":"caught_target");
        add(qb,"attempts");add(qb,"completions");add(qb,"passing_yards",y);add(r,"targets");add(r,"receptions");add(r,"receiving_yards",y);if(td){add(qb,"passing_tds");add(r,"receiving_tds")}lose(r)}
    else if(event===2||event===5){const qb=pick("attempts");add(qb,"attempts");if(event===5)add(qb,"passing_interceptions");if(e.target_mark)add(pick("targets"),"targets")}
    else if(event===3&&e.fumble&&e.action==="dropback")lose(pick("attempts"));
    if(e.action==="kneel"){const qb=pick("attempts");add(qb,"carries");add(qb,"rushing_yards",y)}
    else if(e.action==="spike")add(pick("attempts"),"attempts");
}
function simulateOnce(model,game,rng){
    const maps=game.player_maps.map(x=>makeRoles(x,rng)),teams=[game.home_team,game.away_team],score=[0,0],events=[];
    const opener=model.openers[Math.floor(rng()*model.openers.length)];
    let halftime;
    const emit=e=>{e.index=events.length;[e.quarter,e.clock]=clockLabel(e.half,e.clock_before);e.text=describe(e,teams);events.push(e)};
    for(let half=1;half<=2;half++){
        const [home,d0,t0,f0,c0,ot0,dt0,hp,ap]=opener[half-1];
        let side=1-home,d=d0,t=t0,f=f0,c=c0,ot=ot0,dt=dt0;
        const before=score.slice();score[0]+=hp;score[1]+=ap;
        emit({kind:"opening",half,clock_before:1800,clock_after:c,side,down:d,distance:t,field:f,score_before:before,score_after:score.slice(),credits:[],lost:[]});
        for(let step=0;c>0&&step<400;step++){
            const k=stateKeys(d,t,f,score[side]-score[1-side],c,half,ot,dt);
            let accepted=null;
            for(let attempt=0;attempt<48;attempt++){
                const row=draw(model,k,c,game.clubs[side],rng);if(!row)continue;
                const [action,y,own,opp,gap,term,he,sw,fd,nd,line,clean,od,dd,huddle,bd,bt,bf,bod,bdd,event,td,fumble,target,finite]=row.slice(9);
                let nf=clean?f-y:f+fd,first=clean?y>=t:nd===1;
                let newd=clean?(first?1:d+1):nd,newt=first?Math.min(10,nf):clean?t-y:t+fd+line;
                if(term){newd=bd;newt=bt;nf=bf}
                const no=ot+(term?bod:od),nt=dt+(term?bdd:dd);
                if(gap>c||(!he&&gap>=c))continue;
                if(!he&&!(newd>=1&&newd<=4&&nf>=1&&nf<=99&&newt>=1&&newt<=nf&&no>=0&&no<=3&&nt>=0&&nt<=3))continue;
                const scoring=td&&[0,1,4].includes(event),ordinary=[0,1,4].includes(event)&&!td&&!fumble&&!own&&!opp;
                if(scoring&&(!term||own<6))continue;
                if(ordinary&&(!finite||y>=f||y<=f-100))continue;
                const yards=scoring?f:finite?y:null;
                // Display invariant retained from the archived validated replay.
                if(yards!==null&&([0,1].includes(action)||action===4)&&([0,1,3,4].includes(event)||action===4)&&(f-yards<0||f-yards>100))continue;
                accepted={action,yards,own,opp,gap,term,he,sw,newd,newt,nf,no,nt,event,td,fumble,target};break;
            }
            if(!accepted)return null; // Reject incomplete path; never invent a finish.
            const a=accepted,pre=score.slice();score[side]+=a.own;score[1-side]+=a.opp;
            const e={kind:"transition",half,clock_before:c,clock_after:a.he?0:c-a.gap,side,down:d,distance:t,field:f,score_before:pre,score_after:score.slice(),
                action:ACTIONS[a.action]||"other",event:a.event,yards:a.yards,offensive_td:!!a.td,fumble:!!a.fumble,terminal:!!a.term,half_end:!!a.he,switch:!!a.sw,
                next_side:a.he?null:a.sw?1-side:side,next_down:a.he?null:a.newd,next_distance:a.he?null:a.newt,next_field:a.he?null:a.nf,target_mark:!!a.target,credits:[],lost:[]};
            addCredits(e,maps[side],rng);emit(e);
            c=e.clock_after;if(a.he)break;
            side=e.next_side;d=a.newd;t=a.newt;f=a.nf;ot=a.sw?a.nt:a.no;dt=a.sw?a.no:a.nt;
        }
        if(c!==0)return null;
        if(half===1)halftime=score.slice();
    }
    return {schema:"prime-live-replay-v1",game_id:game.game_id,forecast_generated_at:game.forecast_generated_at,home_team:teams[0],away_team:teams[1],scope:"regulation_only",halftime,final_score:score.slice(),events,
        limitations:["New game generated from prior historical snap transitions; the previous snap determines the next game state. No target-game plays are used.","Independent regulation simulation, separate from the weighted pregame forecast. Special teams, penalties and conversion scoring can be bundled; unassigned players stay unassigned.","No overtime; player availability is unverified."]};
}
function completePath(model,game,rng){
    for(let attempt=1;attempt<=16;attempt++){const r=simulateOnce(model,game,rng);if(r){r.path_attempts=attempt;return r}}
    throw Error("Could not generate a valid complete regulation path. Please run a new simulation.");
}
function simulateRaw(model,game,seed){const r=completePath(model,game,randomFor(seed));r.seed=seed>>>0;return r}
function simulate(model,game,seed){
    // Sample independent complete trajectories; importance-resample using the
    // pregame calibrated score distribution, not a selected score or script.
    // Streaming weighted reservoir uses O(one path) memory.
    const rng=randomFor(seed),cal=game.calibration;
    if(!cal)return simulateRaw(model,game,seed);
    const n=cal.candidate_count,b=cal.coefficients;
    let selected=null,logTotal=-Infinity,attempts=0;
    for(let i=0;i<n;i++){
        const r=completePath(model,game,rng),[h,a]=r.final_score;
        attempts+=r.path_attempts;
        const logw=b[0]*h/10+b[1]*a/10+b[2]*Number(h>a)+b[3]*Number(h===a);
        const mx=Math.max(logTotal,logw),newTotal=mx+Math.log(Math.exp(logTotal-mx)+Math.exp(logw-mx));
        if(rng()<Math.exp(logw-newTotal))selected=r;
        logTotal=newTotal;
    }
    selected.seed=seed>>>0;selected.path_attempts=attempts;selected.candidate_paths=n;
    selected.limitations[1]="A fresh batch of state-dependent paths is sampled using pregame matchup score-strength weights. No score is forced; fantasy projections retain their separate joint calibration. Special teams and conversions may be bundled.";
    return selected;
}
const rootPath="research-preview/sim-model/";let manifestPromise=null;const kernels=new Map();
async function fetchJSON(file){const a=await fetch(rootPath+file,{cache:"no-cache"});if(!a.ok)throw Error("Live simulation data is not yet available for this forecast.");return a.json()}
async function load(game){
    if(!manifestPromise)manifestPromise=fetchJSON("manifest.json").catch(e=>{manifestPromise=null;throw e});
    const m=await manifestPromise,g=m.games?.[game.game_id];
    if(m.schema!=="prime-live-sim-manifest-v1"||!g||g.forecast_generated_at!==game.generated_at||g.home_team!==game.home_team||g.away_team!==game.away_team)throw Error("Live simulation model does not match this forecast.");
    if(!kernels.has(g.fold))kernels.set(g.fold,fetchJSON(g.fold).then(compile).catch(e=>{kernels.delete(g.fold);throw e}));
    return {model:await kernels.get(g.fold),game:g};
}
const api={compile,simulate,simulateRaw,simulateOnce,stateKeys,randomFor,freshSeed,load,STATS};
if(typeof module!=="undefined"&&module.exports)module.exports=api;else root.PrimeLiveSim=api;
})(typeof globalThis!=="undefined"?globalThis:this);
