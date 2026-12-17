/* PRIME frozen simulation replay. No browser-side fabrication of plays. */
(()=>{"use strict";
const E=(tag,text,cls)=>{const n=document.createElement(tag);if(text!==undefined)n.textContent=String(text);if(cls)n.className=cls;return n},add=(n,...v)=>{n.append(...v);return n},B=(label,fn,cls="btn")=>{const b=E("button",label,cls);b.type="button";b.onclick=fn;return b},pct=x=>(100*x).toFixed(2)+"%";
const SVG="http://www.w3.org/2000/svg",S=(tag,a={},t)=>{const n=document.createElementNS(SVG,tag);for(const [k,v] of Object.entries(a))n.setAttribute(k,v);if(t!==undefined)n.textContent=t;return n};
const stats={attempts:"ATT",completions:"CMP",passing_yards:"PASS YDS",passing_tds:"PASS TD",passing_interceptions:"INT",carries:"CAR",rushing_yards:"RUSH YDS",rushing_tds:"RUSH TD",targets:"TGT",receptions:"REC",receiving_yards:"REC YDS",receiving_tds:"REC TD"};
let dispose=()=>{};
const COLORS={ARI:"#97233f",ATL:"#a71930",BAL:"#513a85",BUF:"#315baf",CAR:"#168ac0",CHI:"#b94f23",CIN:"#e45c22",CLE:"#b94c21",DAL:"#8b9fb6",DEN:"#e36329",DET:"#1689c7",GB:"#a18b36",HOU:"#b53343",IND:"#3466ac",JAX:"#07818a",KC:"#c62939",LA:"#376bd0",LAC:"#1996c7",LV:"#83909a",MIA:"#079a9d",MIN:"#7251b4",NE:"#284b78",NO:"#b49a64",NYG:"#365caa",NYJ:"#27845f",PHI:"#21877e",PIT:"#cda644",SEA:"#5b8f36",SF:"#b42b3e",TB:"#c43b39",TEN:"#438bbd",WAS:"#93454a"};
const YARD=5, spot=(side,field)=>side===0?80+YARD*field:580-YARD*field;
const spotLabel=f=>f===50?"50-yard line":f===0?"Goal line":f===100?"Own goal line":f<50?"Opponent "+f:"Own "+(100-f);
function playGeometry(e){
    const start=spot(e.side,e.field),dir=e.side===0?-1:1;
    const measurable=e.kind==="transition"&&Number.isFinite(e.yards)&&(["dropback","rush","kneel"].includes(e.action))&&([0,1,3,4].includes(e.event)||e.action==="kneel");
    const endField=measurable?e.field-e.yards:e.field;
    const valid=endField>=0&&endField<=100;
    const end=valid?spot(e.side,endField):start;
    const adjustment=measurable&&valid&&!e.terminal&&e.next_side===e.side&&Number.isFinite(e.next_field)?endField-e.next_field:0;
    return {start,end,endField,dir,measurable,valid,adjustment,yards:measurable?e.yards:null};
}
function scoring(e,teams){
    const result=[];
    for(let side=0;side<2;side++){
        const points=e.score_after[side]-e.score_before[side];
        if(points<=0)continue;
        const touchdown=side===e.side&&e.offensive_td&&[0,1,4].includes(e.event)&&points>=6;
        const fg=side===e.side&&e.action==="field_goal"&&points===3;
        const actor=e.credits.find(x=>x.side===side&&["receiving_tds","rushing_tds"].includes(x.stat));
        const title=touchdown?"TOUCHDOWN":fg?"FIELD GOAL":side!==e.side?"DEFENSIVE / RETURN SCORE":"SCORING PLAY";
        const subtitle=touchdown?(actor&&actor.name!=="Unassigned player"?actor.name+" · ":"")+Math.abs(e.yards)+"-yard touchdown"+(points>6?" · conversion bundled":""):fg?"Field goal is good": "Points recorded in simulated transition";
        result.push({side,team:teams[side],points,title,subtitle,kind:touchdown?"td":fg?"fg":"other"});
    }
    return result;
}
function playText(e,scores){
    const base=e.text.replace(/ Scoring bundle:.*?\.(?= End of half\.|$)/,"").replace(/ End of half\.$/,"");
    if(e.action==="field_goal")return scores.some(s=>s.kind==="fg")?"Field goal is GOOD!":base+" No field-goal points credited.";
    return base;
}
function field(home,away){
    const v=S("svg",{viewBox:"0 0 660 300",role:"img","aria-label":"Simulated football field, ball and first down marker"});
    v.append(S("rect",{x:0,y:0,width:660,height:300,rx:12,fill:"#10251e"}),S("rect",{x:30,y:28,width:600,height:244,rx:4,fill:"#244e38",stroke:"#b8c9b9","stroke-width":1.5}));
    for(let i=0;i<10;i+=2)v.append(S("rect",{x:80+i*50,y:28,width:50,height:244,fill:"#ffffff","fill-opacity":.035}));
    const left=S("rect",{x:30,y:28,width:50,height:244,fill:COLORS[away]||"#344255",class:"replay-endzone"}),right=S("rect",{x:580,y:28,width:50,height:244,fill:COLORS[home]||"#665331",class:"replay-endzone"});v.append(left,right);
    for(let i=0;i<=10;i++){let x=80+i*50;v.append(S("line",{x1:x,x2:x,y1:28,y2:272,stroke:"#e1e8db","stroke-opacity":.65,"stroke-width":i===0||i===10?2:1}));if(i>0&&i<10){let label=Math.min(i,10-i)*10;v.append(S("text",{x,y:62,fill:"#dce8dd","font-size":15,"text-anchor":"middle"},label),S("text",{x,y:252,fill:"#dce8dd","font-size":15,"text-anchor":"middle"},label))}}
    for(let i=0;i<100;i++){let x=80+i*5;for(const y of [129,171])v.append(S("line",{x1:x,x2:x,y1:y-3,y2:y+3,stroke:"#c7d9c9","stroke-opacity":.55,"stroke-width":.65}))}
    for(const [x,t] of [[55,away],[605,home]])v.append(S("text",{x,y:150,transform:"rotate(-90 "+x+" 150)",fill:"#fff","font-size":18,"font-weight":800,"text-anchor":"middle"},t));
    const line=S("line",{stroke:"#a5c9ff","stroke-width":3,"stroke-dasharray":"6 4",y1:28,y2:272}),first=S("line",{stroke:"#f2d178","stroke-width":3,y1:28,y2:272}),trail=S("line",{stroke:"#f2d178","stroke-width":5,"stroke-linecap":"round",y1:150,y2:150}),startDot=S("circle",{cy:150,r:4,fill:"#a5c9ff"}),endDot=S("circle",{cy:150,r:5,fill:"#f2d178"}),gain=S("text",{y:119,fill:"#fff","font-weight":800,"font-size":13,"text-anchor":"middle",stroke:"#10251e","stroke-width":4,"paint-order":"stroke"}),ball=S("g",{class:"replay-ball"});
    ball.append(S("circle",{r:14,fill:"#111e17",stroke:"#fff","stroke-width":2}),S("ellipse",{rx:9,ry:5,fill:"#d6ac71",transform:"rotate(-25)"}),S("path",{d:"M-4 0H4",stroke:"#fff","stroke-width":1.2}));
    v.append(line,first,trail,startDot,endDot,gain,ball);
    let animation=null;
    return {v,update(e,scores,animate=true){
        const g=playGeometry(e),marker=spot(e.side,Math.max(0,e.field-e.distance));
        for(const [n,x] of [[line,g.start],[first,marker]]){n.setAttribute("x1",x);n.setAttribute("x2",x)}
        trail.setAttribute("x1",g.start);trail.setAttribute("x2",g.end);
        startDot.setAttribute("cx",g.start);endDot.setAttribute("cx",g.end);gain.setAttribute("x",(g.start+g.end)/2);
        gain.textContent=g.measurable&&g.valid?(g.yards>0?"+":"")+g.yards+" YD":"";
        v.dataset.startX=g.start;v.dataset.endX=g.end;v.dataset.creditedYards=g.measurable&&g.valid?g.yards:"";v.dataset.geometryValid=String(g.valid);
        if(animation)animation.cancel();
        const from="translate("+g.start+"px,150px)",to="translate("+g.end+"px,150px)";
        ball.style.transform=to;
        if(animate&&g.valid&&g.start!==g.end&&typeof ball.animate==="function"&&!matchMedia("(prefers-reduced-motion: reduce)").matches)animation=ball.animate([{transform:from},{transform:to}],{duration:320,easing:"ease-out"});
        left.classList.toggle("score-endzone",scores.some(x=>x.side===0&&x.kind==="td"));right.classList.toggle("score-endzone",scores.some(x=>x.side===1&&x.kind==="td"));
        return g;
    }};
}

function mount(game,container){dispose();let dead=false,timer=null;dispose=()=>{dead=true;clearTimeout(timer)};const panel=E("section",undefined,"panel replay-panel section"),head=add(E("div",undefined,"section-head"),add(E("div"),E("h2","Simulation replay"),E("p","A representative realized game from the weighted simulation ensemble."))),launch=B("Run game simulation →",load,"btn btn-primary"),body=E("div");head.append(launch);panel.append(head,body);const sections=[...container.children];const before=sections.find(n=>n.querySelector?.("h2")?.textContent==="Player projections");container.insertBefore(panel,before||null);
async function load(){launch.disabled=true;body.replaceChildren(E("p","Loading verified simulation path…"));try{const resp=await fetch("research-preview/replays/"+game.game_id+".json",{cache:"no-store"});if(!resp.ok)throw Error("Replay is not available for this forecast snapshot yet.");const r=await resp.json();if(dead)return;if(r.schema!=="prime-replay-v1"||r.game_id!==game.game_id||r.forecast_generated_at!==game.generated_at||r.scope!=="regulation_only"||!r.events?.length)throw Error("Replay does not match the current forecast snapshot.");launch.hidden=true;render(r)}catch(err){if(dead)return;body.replaceChildren(E("p",err.message,"note"));launch.disabled=false}}
function render(r){const teams=[r.home_team,r.away_team],events=r.events;let pos=0,playing=false,speed=1;const scoreboard=E("div",undefined,"replay-scoreboard"),label=E("div",undefined,"replay-clock"),action=E("div",undefined,"replay-action"),desc=E("p",undefined,"replay-description"),fieldView=field(teams[0],teams[1]),celebration=E("div",undefined,"replay-celebration"),spotInfo=E("div",undefined,"replay-spot-info"),progress=E("input");celebration.setAttribute("role","status");progress.type="range";progress.min=0;progress.max=events.length-1;progress.value=0;progress.setAttribute("aria-label","Replay timeline");const indicator=E("span","","small muted"),play=B("Play",()=>{if(pos===events.length-1)pos=0;playing=!playing;draw();schedule()},"btn btn-primary"),back=B("←",()=>jump(pos-1)),next=B("→",()=>jump(pos+1)),reset=B("Restart",()=>jump(0)),speedSel=E("select");speedSel.setAttribute("aria-label","Replay speed");for(const v of [.5,1,2,4,8]){const o=E("option",v+"×");o.value=v;speedSel.append(o)}speedSel.value="1";speedSel.onchange=()=>{speed=Number(speedSel.value);schedule()};progress.oninput=()=>jump(Number(progress.value));
const feed=E("div",undefined,"replay-feed"),running=E("div",undefined,"tablewrap replay-running"),rows=[];for(const e of events){const scores=scoring(e,teams);const b=B(" ",()=>jump(e.index),"replay-event"+(scores.length?" scoring-event":""));const text=E("span",undefined,"replay-event-text");if(scores.length)text.append(...scores.map(x=>E("strong",x.team+" "+x.title+" +"+x.points,"replay-feed-score-tag")));text.append(E("span",playText(e,scores)));b.replaceChildren(E("span","Q"+e.quarter+" "+e.clock,"replay-event-clock"),text,E("span",e.score_after[1]+"–"+e.score_after[0],"replay-event-score"));feed.append(b);rows.push(b)}
body.replaceChildren(add(E("div",undefined,"replay-banner"),E("div","REGULATION SIMULATION","eyebrow"),E("p","Most probable regulation score: "+teams[1]+" "+r.modal_score[1]+" – "+teams[0]+" "+r.modal_score[0]+" · weighted score probability "+pct(r.modal_score_probability)+". This is a representative path, not the probability of its exact sequence.")),scoreboard,label,add(E("div",undefined,"replay-field-wrap"),fieldView.v,celebration),action,desc,spotInfo,add(E("div",undefined,"replay-controls"),play,back,next,reset,speedSel,indicator),progress,add(E("div",undefined,"replay-columns"),add(E("div"),E("h3","Play-by-play"),feed),add(E("div"),E("h3","Running player statistics"),running)),add(E("details"),E("summary","Simulation limitations"),...r.limitations.map(x=>E("p",x,"small muted"))));
function jump(i){playing=false;clearTimeout(timer);pos=Math.max(0,Math.min(events.length-1,i));draw()}
function schedule(){clearTimeout(timer);if(!playing||dead)return;timer=setTimeout(()=>{if(pos>=events.length-1){playing=false;draw();return}pos++;draw();schedule()},Math.max(scoring(events[pos],teams).length?1000:120,(scoring(events[pos],teams).length?2100:850)/speed))}
let lastDraw=-1;
function draw(){if(dead)return;const e=events[pos],scores=scoring(e,teams),changed=lastDraw!==pos;lastDraw=pos;
const scoreTile=side=>{const hit=scores.find(x=>x.side===side);const tile=add(E("div",undefined,"replay-team-score"+(hit?" scored":"")),E("span",teams[side]),E("strong",e.score_after[side]));tile.style.setProperty("--team-accent",COLORS[teams[side]]||"#d7b66c");if(hit)tile.append(E("span","+"+hit.points,"score-increase"));return tile};
scoreboard.replaceChildren(scoreTile(1),E("span","AT","muted small"),scoreTile(0));
label.textContent="Q"+e.quarter+" · "+e.clock+" · "+teams[e.side]+" possession"+(pos===events.length-1?" · END OF REGULATION":"");
const g=fieldView.update(e,scores,changed);
action.textContent=e.kind==="opening"?"Opening possession":e.down+(e.down===1?"st":e.down===2?"nd":e.down===3?"rd":"th")+" & "+e.distance+" · "+spotLabel(e.field)+(e.switch?" · Possession changes":"");
desc.textContent=playText(e,scores);
celebration.replaceChildren();
if(scores.length){for(const x of scores){const card=add(E("div",undefined,"score-celebration "+x.kind+(changed?" animate":"")),E("span",x.team+" · +"+x.points,"score-celebration-kicker"),E("strong",x.title),E("span",x.subtitle));card.style.setProperty("--team-accent",COLORS[x.team]||"#d7b66c");celebration.append(card)}}
spotInfo.replaceChildren();
if(g.measurable&&g.valid){spotInfo.append(E("strong",(g.yards>0?"+":"")+g.yards+" yards","replay-yard-chip"),E("span",spotLabel(e.field)+" → "+spotLabel(g.endField),"replay-spot-label"))}
else if(g.measurable&&!g.valid)spotInfo.append(E("span","Source gain exceeds field geometry; movement not drawn.","replay-adjustment"));
else spotInfo.append(E("span","No credited ball movement shown for this transition.","replay-spot-label"));
if(g.adjustment!==0)spotInfo.append(E("span","Next-state spot adjustment: "+(g.adjustment>0?"+":"")+g.adjustment+" yd · sampled, not player yardage.","replay-adjustment"));
if(e.next_side!==null&&e.next_side!==undefined&&e.next_field!==null&&(e.switch||g.adjustment!==0||!g.measurable))spotInfo.append(E("span","Next snap: "+teams[e.next_side]+" · "+spotLabel(e.next_field),"replay-spot-label"));
if(e.half_end)spotInfo.append(E("strong",e.half===1?"HALFTIME":"END OF REGULATION","replay-yard-chip"));
progress.value=pos;indicator.textContent=(pos+1)+" / "+events.length;play.textContent=playing?"Pause":pos===events.length-1?"Replay":"Play";back.disabled=pos===0;next.disabled=pos===events.length-1;rows.forEach((b,i)=>{b.classList.toggle("current",i===pos);if(i===pos)b.setAttribute("aria-current","step");else b.removeAttribute("aria-current")});const target=rows[pos];feed.scrollTop=target.offsetTop-feed.offsetTop-feed.clientHeight/2+target.clientHeight/2;
const map=new Map();for(let i=0;i<=pos;i++)for(const v of events[i].credits){const key=v.side+"|"+v.actor;if(!map.has(key))map.set(key,{name:v.name,team:teams[v.side],values:{}});const p=map.get(key);p.values[v.stat]=(p.values[v.stat]||0)+v.value}const table=E("table");table.append(add(E("thead"),add(E("tr"),...["Player","Passing","Rushing","Receiving"].map(x=>E("th",x)))));const tb=E("tbody");for(const p of [...map.values()].sort((a,b)=>a.team.localeCompare(b.team)||a.name.localeCompare(b.name))){const v=p.values;const pass=(v.completions||0)+"/"+(v.attempts||0)+" · "+(v.passing_yards||0)+" yd · "+(v.passing_tds||0)+" TD";const rush=(v.carries||0)+" · "+(v.rushing_yards||0)+" yd · "+(v.rushing_tds||0)+" TD";const rec=(v.receptions||0)+"/"+(v.targets||0)+" · "+(v.receiving_yards||0)+" yd · "+(v.receiving_tds||0)+" TD";tb.append(add(E("tr"),E("td",p.name+" · "+p.team),E("td",pass),E("td",rush),E("td",rec)))}table.append(tb);running.replaceChildren(table)}
draw();playing=true;draw();schedule()}
}
window.PrimeReplay={mount,stop:()=>dispose(),geometry:playGeometry,scoring};
})();
