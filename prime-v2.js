"use strict";
const $=id=>document.getElementById(id), el=(tag,txt,cls)=>{const n=document.createElement(tag);if(txt!==undefined)n.textContent=String(txt);if(cls)n.className=cls;return n};
const add=(n,...children)=>{n.append(...children);return n}, box=(cls,...children)=>add(el("div",undefined,cls),...children);
const fmt=(v,d=1)=>Number.isFinite(Number(v))?Number(v).toFixed(d):"—", pct=v=>fmt(v*100)+"%", integer=v=>Number(v).toLocaleString("en-US");
const date=v=>new Intl.DateTimeFormat("en-US",{weekday:"short",month:"short",day:"numeric",hour:"numeric",minute:"2-digit",timeZone:"America/Detroit",timeZoneName:"short"}).format(new Date(v));
const names={ARI:"Cardinals",ATL:"Falcons",BAL:"Ravens",BUF:"Bills",CAR:"Panthers",CHI:"Bears",CIN:"Bengals",CLE:"Browns",DAL:"Cowboys",DEN:"Broncos",DET:"Lions",GB:"Packers",HOU:"Texans",IND:"Colts",JAX:"Jaguars",KC:"Chiefs",LA:"Rams",LAC:"Chargers",LV:"Raiders",MIA:"Dolphins",MIN:"Vikings",NE:"Patriots",NO:"Saints",NYG:"Giants",NYJ:"Jets",PHI:"Eagles",PIT:"Steelers",SEA:"Seahawks",SF:"49ers",TB:"Buccaneers",TEN:"Titans",WAS:"Commanders"};
const roleNames={QB:"Quarterback",RB:"Running back",WR:"Wide receiver",TE:"Tight end"};
const state={manifest:null,games:[],players:[],page:"dashboard",game:null,sort:"ppr",forecastError:null,forecastPending:false};
const dataRoot="research-preview/data/";
let disposeCurrentGames=()=>{};
const link=(label,href,cls="btn")=>{const a=el("a",label,cls);a.href=href;return a};
const button=(label,fn,cls="btn")=>{const b=el("button",label,cls);b.type="button";b.addEventListener("click",fn);return b};
function logo(team,large=false){
  const b=el("span",undefined,"team-logo"+(large?" large":""));
  const fallback=el("span",team,"team-logo-fallback");b.append(fallback);
  if(!Object.hasOwn(names,team))return b;
  const i=el("img");i.alt="";i.loading=large?"eager":"lazy";i.decoding="async";
  i.addEventListener("load",()=>{fallback.remove();i.classList.add("loaded");},{once:true});
  i.addEventListener("error",()=>i.remove(),{once:true});
  i.src="assets/team-logos/"+team+".png";
  b.append(i);
  return b;
}
function pageHead(k,title,desc,action){const a=box("page-head",box("",el("div",k,"eyebrow"),el("h1",title),el("p",desc)));if(action)a.append(action);return a}
function kpi(label,value,meta){return box("kpi",el("span",label,"kpi-label"),el("strong",value,"kpi-value"),el("span",meta,"kpi-meta"))}
function sectionHead(title,sub,action){const h=box("section-head",box("",el("h2",title),el("p",sub)));if(action)h.append(action);return h}
function winTrack(s){const b=el("div",undefined,"win-track");b.setAttribute("role","img");b.setAttribute("aria-label","Away win "+pct(s.away_win)+"; home win "+pct(s.home_win)+"; tie "+pct(s.tie));const a=el("span");a.style.width=(100*s.away_win)+"%";b.append(a);return b}
function statusText(p){const a=p.availability_evidence||{};const status=a.roster_status||[],reports=a.injury_report_status||[];const flags=a.flags||[];if(reports.length)return reports.join(", ")+" · unverified";if(flags.includes("OTHER_TEAM_ROSTER_EVIDENCE"))return "Team discrepancy";if(flags.includes("CURRENT_WEEK_ROSTER_NOT_MATCHED"))return "Roster unmatched";if(status.length&&!status.includes("ACT"))return status.join("/")+" · review";return "Unverified"}
function isReview(p){return statusText(p)!=="Unverified"}
function gameCard(g){const s=g.score,m=g.simulation;const a=link("","#matchup/"+g.game_id,"game-card");a.setAttribute("aria-label",g.away_team+" at "+g.home_team+" matchup");const line=(team,score,win)=>box("team-line",logo(team),el("strong",team),el("span",pct(win),"muted small"),el("span",fmt(score),"score"+(win>.5?" gold":"")));a.append(box("game-top",el("span",date(g.kickoff)),el("span",Date.now()>=Date.parse(g.kickoff)?"ARCHIVED":"PREGAME","pill")),line(g.away_team,s.away_mean,s.away_win),line(g.home_team,s.home_mean,s.home_win),winTrack(s),box("game-bottom",el("span","Total "+fmt(s.total_mean)),el("span",integer(m.valid)+" paths")));return a}
function tile(label,stat,detail){return box("scenario-tile",el("span",label,"kpi-label"),el("strong",stat),el("span",detail,"metric-note"))}
function playerName(p){const b=button(p.name||p.player_id,()=>showPlayer(p),"name-btn");return box("player-cell",logo(p.team),box("",b,el("div",p.team+" · "+p.position,"player-meta")))}
function leaderList(players,n){return box("",...players.slice(0,n).map((p,i)=>box("list-row",box("player-cell",el("span",i+1,"rank"),playerName(p)),el("strong",fmt(p.point_ppr),"ppr"))))}
function ranked(players){return [...players].sort((a,b)=>b.point_ppr-a.point_ppr||a.player_id.localeCompare(b.player_id))}
function overview(){const m=state.manifest,g=state.games,p=ranked(state.players.filter(x=>x.prior_active));const top=g.slice(0,4);const out=el("div");out.append(pageHead("2026 SEASON / WEEK "+m.week,"Football intelligence","Game forecasts, correlated simulations and fantasy insights in one place.",link("Explore all games →","#week","btn btn-primary")),box("kpis",kpi("Matchups",m.games,"Week "+m.week+" slate"),kpi("Simulation paths",integer(m.valid_paths),"Valid regulation paths"),kpi("Player forecasts",integer(m.players),"QB · RB · WR · TE"),kpi("Paths per game",integer(m.attempts/m.games),"Frozen pregame ensemble")),box("section",sectionHead("Featured matchups","Upcoming slate, ordered by kickoff.",link("All games →","#week")),box("game-grid",...top.map(gameCard))),box("section panel ratings-promo",sectionHead("Team ratings","Opponent-adjusted NFL offensive, defensive and overall efficiency.",link("View all 32 teams →","#ratings"))),box("section split",box("panel",sectionHead("Fantasy leaders","Full-game PPR points · prior-active candidates",link("Rankings →","#fantasy")),leaderList(p,8)),box("panel",sectionHead("Model intelligence","A frozen forecast, not a live scoreboard"),box("info-list",box("",el("h3","Game score model"),el("p","Opponent-adjusted scoring model with empirical full-game overtime score adjustment.")),box("",el("h3","Integrated simulations"),el("p","10,000 correlated regulation paths per matchup. Player distributions and halftime scores are retained.")),box("",el("h3","Availability quality"),el("p",m.roster_matched+" of "+m.players+" matched roster records; active lineups remain unverified.")),box("",el("h3","Validation"),el("p","Historical replay passed. Prospective Week "+m.week+" results have not yet been graded.")),link("Read model methodology →","#model")))));return out}
function control(label,tag,opts){const n=el(tag);n.setAttribute("aria-label",label);if(tag==="select")for(const [v,t] of opts){const o=el("option",t);o.value=v;n.append(o)}else{n.type="search";n.placeholder=opts}const l=add(el("label",label,"field-control"),n);return [l,n]}
function gamesPage(){const out=el("div");out.append(pageHead("WEEKLY SLATE","Game predictions","Projected mean scores and win probabilities from the selected full-game model."));const [teamLabel,team]=control("Team","select",[["","All teams"],...Object.keys(names).sort().map(t=>[t,t+" · "+names[t]])]);const [sortLabel,sort]=control("Sort","select",[["kickoff","Kickoff"],["total","Projected total"],["confidence","Win probability"]]);const [searchLabel,search]=control("Search","input","Team or matchup");searchLabel.classList.add("grow");const grid=box("game-grid");const count=el("p","","small");function render(){let g=state.games.filter(x=>(!team.value||[x.home_team,x.away_team].includes(team.value))&&([x.home_team,x.away_team,names[x.home_team],names[x.away_team]].join(" ").toLowerCase().includes(search.value.toLowerCase().trim())));if(sort.value==="total")g.sort((a,b)=>b.score.total_mean-a.score.total_mean);else if(sort.value==="confidence")g.sort((a,b)=>Math.max(b.score.home_win,b.score.away_win)-Math.max(a.score.home_win,a.score.away_win));grid.replaceChildren(...g.map(gameCard));if(!g.length)grid.append(el("p","No matchups match your filters.","empty"));count.textContent=g.length+" of "+state.games.length+" matchups"}for(const n of [team,sort,search])n.addEventListener(n===search?"input":"change",render);out.append(box("filters",teamLabel,sortLabel,searchLabel),box("section",count,grid));render();return out}
function rangeCell(p){const d=p.distribution;const t=box("range-track");const mark=el("i");const denominator=d.p90-d.p10;mark.style.left=(denominator>0?Math.max(0,Math.min(100,100*(d.p50-d.p10)/denominator)):50)+"%";t.append(mark);return box("range",el("span",fmt(d.p10)),t,el("span",fmt(d.p90)))}
function tablePlayers(players,allTeams=true){const out=el("div");const [roleLabel,role]=control("Position","select",[["","All positions"],...Object.keys(roleNames).map(t=>[t,t+" · "+roleNames[t]])]);const teams=[...new Set(players.map(p=>p.team))].sort();const [teamLabel,team]=control("Team","select",[["","All teams"],...teams.map(t=>[t,t+" · "+names[t]])]);const [sortLabel,sort]=control("Sort","select",[["ppr","Projected PPR"],["ceiling","P90 ceiling"],["floor","P10 floor"],["prob20","20+ probability"]]);const [searchLabel,search]=control("Player search","input","Name or ID");searchLabel.classList.add("grow");const active=el("input");active.type="checkbox";active.checked=allTeams;const activeLabel=add(el("label",undefined,"filter-check"),active,el("span","Prior-active only"));const table=el("table",undefined,"fantasy-table");table.setAttribute("aria-label","Fantasy player projections");const headers=["#","Player","Proj. PPR","P10–P90","20+","Range scope","Availability"];const body=el("tbody");table.append(add(el("thead"),add(el("tr"),...headers.map(h=>{const x=el("th",h);x.scope="col";return x}))),body);const count=el("span");const next=button("Next",()=>{page++;render(false)}),prev=button("Previous",()=>{page--;render(false)});let page=0;const size=30;
function render(reset=true){if(reset)page=0;let q=players.filter(p=>(!role.value||p.position===role.value)&&(!team.value||p.team===team.value)&&(!active.checked||p.prior_active)&&((p.name||"")+" "+p.player_id).toLowerCase().includes(search.value.toLowerCase().trim()));const key=p=>sort.value==="ceiling"?p.distribution.p90:sort.value==="floor"?p.distribution.p10:sort.value==="prob20"?p.distribution.prob_at_least_20:p.point_ppr;q.sort((a,b)=>key(b)-key(a)||a.player_id.localeCompare(b.player_id));page=Math.max(0,Math.min(page,Math.max(0,Math.ceil(q.length/size)-1)));body.replaceChildren();q.slice(page*size,(page+1)*size).forEach((p,i)=>{const tr=el("tr");tr.append(el("td",page*size+i+1,"rank"),add(el("td"),playerName(p)),el("td",fmt(p.point_ppr),"ppr"),add(el("td"),rangeCell(p)),el("td",pct(p.distribution.prob_at_least_20)),el("td",p.distribution.scope==="full_game"?"Full game":"Regulation"),add(el("td"),el("span",statusText(p),"pill"+(isReview(p)?" warn":""))));body.append(tr)});if(!q.length){const td=el("td","No matching players.","empty");td.colSpan=headers.length;body.append(add(el("tr"),td))}count.textContent=q.length?(page*size+1)+"–"+Math.min((page+1)*size,q.length)+" of "+q.length+" players":"0 players";prev.disabled=page===0;next.disabled=(page+1)*size>=q.length}
for(const n of [role,team,sort,search,active])n.addEventListener(n===search?"input":"change",()=>render());const wrap=box("tablewrap fantasy-wrap",table);wrap.tabIndex=0;wrap.setAttribute("role","region");wrap.setAttribute("aria-label","Scrollable fantasy projections");out.append(box("filters fantasy-filters",roleLabel,teamLabel,sortLabel,searchLabel,activeLabel),el("p","Swipe table to see ranges and availability →","table-scroll-hint"),wrap,box("table-footer",count,box("player-cell",prev,next)));render();return out}
function showPlayer(p){$("player-title").textContent=p.name||p.player_id;const d=p.distribution,a=p.availability_evidence;const stats=Object.entries(p.regulation_stat_summary).filter(([k,v])=>k!=="ppr"&&(v.mean!==0||v.p90!==0));const ordered=stats.length?stats:Object.entries(p.regulation_stat_summary).filter(([k])=>k!=="ppr");$("player-detail").replaceChildren(box("player-cell",logo(p.team,true),box("",el("h3",names[p.team]+" · "+roleNames[p.position]),el("p",statusText(p)))),...(Number.isFinite(p.original_point_ppr)&&Math.abs(p.return_role_delta)>.05?[box("note",el("strong","Return-role scenario"),el("p","Original "+fmt(p.original_point_ppr)+" PPR → revised "+fmt(p.point_ppr)+" PPR. Conditional on resumed role; game-day availability unverified."))]:[]),box("dialog-kpis",kpi("Projected PPR",fmt(p.point_ppr),"Full-game point model"),kpi("P10–P90",fmt(d.p10)+"–"+fmt(d.p90),d.scope.replaceAll("_"," ")),kpi("20+ PPR",pct(d.prob_at_least_20),"Selected marginal range")),el("h2","Regulation statistical projections"),el("p","Weighted mean and central 80% interval from the joint simulation.","small"),box("statgrid",...ordered.map(([k,v])=>tile(k.replaceAll("_"," "),fmt(v.mean),fmt(v.p10)+" – "+fmt(v.p90)))),box("note",el("strong","Availability unverified"),el("p","Roster: "+(a.roster_status.join(", ")||"not matched")+" · Injury: "+(a.injury_report_status.join(", ")||"no report matched")+". Projections are not injury adjusted.")));$("player-dialog").showModal()}
function heroTeam(team,score,win){return box("hero-team",logo(team,true),el("span",names[team]||team,"hero-name"),el("strong",fmt(score),"hero-score"+(win>.5?" gold":"")),el("span",pct(win)+" win probability","small muted"))}
function matchupPage(g){const out=el("div"),s=g.score,m=g.simulation;const [label,select]=control("Choose matchup","select",state.games.map(x=>[x.game_id,x.away_team+" @ "+x.home_team]));select.value=g.game_id;select.addEventListener("change",()=>location.hash="matchup/"+select.value);out.append(box("breadcrumbs",link("All games","#week",""),el("span","/"),el("span",g.away_team+" @ "+g.home_team)),pageHead("MATCHUP CENTER",names[g.away_team]+" at "+names[g.home_team],date(g.kickoff)+" · Frozen pregame research snapshot",box("filters",label)),box("hero",box("hero-top",el("span","FULL-GAME SCORE FORECAST"),el("span","Empirical OT score adjustment","pill")),box("scoreboard",heroTeam(g.away_team,s.away_mean,s.away_win),el("span","AT","hero-vs"),heroTeam(g.home_team,s.home_mean,s.home_win)),winTrack(s),box("hero-prob",el("span",g.away_team+" "+pct(s.away_win)),el("span","Tie "+pct(s.tie)),el("span",g.home_team+" "+pct(s.home_win)))),box("kpis",kpi("Projected total",fmt(s.total_mean),"Central 80%: "+s.total_p10+"–"+s.total_p90),kpi("Home margin",fmt(s.margin_mean),"Home minus away"),kpi("Regulation paths",integer(m.valid),integer(m.attempts)+" attempts"),kpi("Effective paths",integer(Math.round(m.effective_paths)),"After path weighting")),box("section panel",sectionHead("Game simulation","Regulation-only joint scenarios; distinct from the selected full-game score forecast."),box("scenario-grid",tile(g.away_team+" halftime",fmt(m.away_halftime.mean),m.away_halftime.p10+"–"+m.away_halftime.p90+" central 80%"),tile(g.home_team+" halftime",fmt(m.home_halftime.mean),m.home_halftime.p10+"–"+m.home_halftime.p90+" central 80%"),tile("Regulation total",fmt(m.total.mean),m.total.p10+"–"+m.total.p90+" central 80%"),tile(g.away_team+" regulation win",pct(m.away_win),"Joint paths"),tile(g.home_team+" regulation win",pct(m.home_win),"Joint paths"),tile("Regulation tie",pct(m.tie),"No player overtime simulation"))),box("section",sectionHead("Player projections","Full-game component PPR; QB intervals full-game, other positions regulation-only."),tablePlayers(g.fantasy,false)));return out}
function fantasy(){return add(el("div"),pageHead("FANTASY FOOTBALL","Weekly player projections","Rank by component PPR or explore the selected probability distributions. Prior-active means historical six-game average of at least five PPR, not confirmed active."),box("note",el("p",state.manifest.return_role_correction?"Conditional return-role estimates: restored workload where established players missed recent offensive opportunities. Lineups unverified; click a player to compare with the original forecast.":"All forecasts are unadjusted for verified injuries. Click a player name for regulation stat means and ranges.")),tablePlayers(state.players,true))}
function model(){const m=state.manifest;return add(el("div"),pageHead("RESEARCH & TRANSPARENCY","Model methodology","The forecast products are intentionally separate. The model is frozen pending prospective evaluation."),box("kpis",kpi("Historical score replay","208/208","Exact 2026 replay"),kpi("Fantasy replay","484","Week 14 component rows"),kpi("Live valid paths",integer(m.valid_paths),"No failed paths in this slate"),kpi("Roster matches",fmt(100*m.roster_matched/m.players)+"%","Not game-day confirmation")),box("section split",box("panel",sectionHead("Forecast architecture","Selected historical models"),box("info-list",box("",el("h3","1. Full-game score estimates"),el("p","Rich half-life-three opponent-adjusted ridge model with empirical residuals and era-local overtime score kernel.")),box("",el("h3","2. Point fantasy projections"),el("p","Projected opportunities, efficiency, touchdown shares and prior residual PPR contribution.")),box("",el("h3","3. Fantasy ranges"),el("p","Standalone empirical full-game QB distribution; weighted integrated regulation paths for RB, WR and TE. The ranges need not have the same mean as the point forecast.")),box("",el("h3","4. Joint scenarios"),el("p","Correlated regulation score, halftime and player-stat paths; no player overtime credit.")))),box("panel",sectionHead("Current limitations","Research only"),box("info-list",...m.warnings.map(w=>el("p",w)),el("p","This is the frozen Week "+m.week+" snapshot. No automatic refresh or prospective grade has been established.")))),box("panel",sectionHead("Provenance","Snapshot and research run identifiers"),box("info-list",el("p","Generated "+date(m.generated_at)),...Object.entries(m.source_runs).map(([k,id])=>link(k+" · run "+id,"https://github.com/csmotherman/NFL-DATA/actions/runs/"+id)),link("Original isolated research preview","/research-preview/"))))}
function route(){
  window.PrimeReplay?.stop();
  disposeCurrentGames();
  const parts=location.hash.slice(1).split("/");
  const routes=["dashboard","week","ratings","matchup","fantasy","model"];
  const r=routes.includes(parts[0])?parts[0]:"dashboard";
  state.page=r;
  $("nav-current").textContent=({dashboard:"Overview",week:"Games",ratings:"Ratings",matchup:"Matchups",fantasy:"Fantasy",model:"Model"}[r]);
  closeNavigation();
  for(const a of document.querySelectorAll("[data-nav]")){
    if(a.dataset.nav===r)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  }
  document.title="PRIME NFL · "+({dashboard:"Overview",week:"Games",ratings:"Ratings",matchup:"Matchups",fantasy:"Fantasy",model:"Model"}[r]);
  document.querySelector(".snapshot").hidden=r==="ratings";
  if(r==="ratings"){
    $("error").hidden=true;$("loading").hidden=true;
    const v=el("div");
    $("app").replaceChildren(v);$("app").hidden=false;
    window.PrimeRatings.mount(v,{el,box,add,pageHead,control,logo,button});
    $("header-week").textContent="Team ratings";
    window.scrollTo({top:0,behavior:"instant"});return;
  }
  if(["dashboard","week","matchup"].includes(r)){
    $("error").hidden=true;$("loading").hidden=true;
    $("header-week").textContent="Current games";
    const v=el("div");$("app").replaceChildren(v);$("app").hidden=false;
    disposeCurrentGames=window.PrimeGames.mount(v,{el,box,add,pageHead,control,logo,button,link,kpi,names},{page:r,gameId:parts[1],onLoaded:m=>{
      $("header-week").textContent=m.season+" · Week "+m.week;
      $("stamp").textContent="Week "+m.week+" · Updated "+date(m.generated_at_utc);
      document.querySelector(".snapshot-note").textContent="Projected scores · not live results";
    }});
    window.scrollTo({top:0,behavior:"instant"});return;
  }
  if(!state.manifest){
    $("header-week").textContent="Research snapshot";
    $("app").hidden=true;
    $("loading").hidden=!!state.forecastError;
    $("error").hidden=!state.forecastError;
    if(state.forecastError){
      $("error").replaceChildren(el("p",state.forecastError),button("Retry",()=>{state.forecastError=null;route();}));
    }else if(!state.forecastPending)start();
    return;
  }
  $("loading").hidden=true;$("error").hidden=true;
  $("header-week").textContent=state.manifest.season+" · Week "+state.manifest.week;
  $("stamp").textContent="Archived Week "+state.manifest.week+" · "+date(state.manifest.generated_at);
  document.querySelector(".snapshot-note").textContent="Archived research snapshot · not current-week projections";
  let v;
  if(r==="week")v=gamesPage();else if(r==="matchup")v=matchupPage(state.games.find(g=>g.game_id===parts[1])||state.games[0]);
  else if(r==="fantasy")v=fantasy();else if(r==="model")v=model();else v=overview();
  $("app").replaceChildren(v);
  if(r==="matchup")window.PrimeReplay?.mount(state.games.find(g=>g.game_id===parts[1])||state.games[0],v);
  $("app").hidden=false;
  window.scrollTo({top:0,behavior:"instant"});
}
async function json(file){const r=await fetch(dataRoot+file,{cache:"no-store"});if(!r.ok)throw Error("Forecast data unavailable ("+r.status+")");return r.json()}
async function start(){state.forecastPending=true;try{const m=await json("manifest.json");if(m.schema!=="prime-matchup-shadow-v2"||m.publication_allowed!==false||!Array.isArray(m.matchups)||!m.matchups.length)throw Error("Invalid research snapshot");const games=await Promise.all(m.matchups.map(async x=>{if(!/^\d{4}_\d{2}_[A-Z0-9]+_[A-Z0-9]+\.json$/.test(x.file))throw Error("Invalid matchup file");const g=await json(x.file);if(g.game_id!==x.game_id||g.schema!==m.schema||g.publication_allowed!==false||g.season!==m.season||g.week!==m.week)throw Error("Mixed forecast data");return g}));const players=games.flatMap(g=>g.fantasy);if(games.length!==m.games||players.length!==m.players)throw Error("Incomplete forecast slate");state.manifest=m;state.games=games.sort((a,b)=>Date.parse(a.kickoff)-Date.parse(b.kickoff));state.players=players;$("stamp").textContent="Week "+m.week+" · Frozen "+date(m.generated_at)+(m.return_role_correction?" · Conditional return-role projections":"");if(m.return_role_correction){document.querySelector(".snapshot-note").textContent="Return-role assumptions · game-day availability unverified";}state.forecastPending=false;state.forecastError=null;if(["fantasy","model"].includes(state.page))route()}catch(e){state.forecastPending=false;state.forecastError=e.message;if(["fantasy","model"].includes(state.page))route()}}
$("nav-toggle").addEventListener("click",()=>{
  const open=document.querySelector(".top").classList.toggle("nav-open");
  $("nav-toggle").setAttribute("aria-expanded",String(open));
  $("nav-toggle").setAttribute("aria-label",(open?"Close":"Open")+" navigation menu");
});
function closeNavigation(){
  const navHadFocus=$("primary-nav").contains(document.activeElement);
  document.querySelector(".top").classList.remove("nav-open");
  $("nav-toggle").setAttribute("aria-expanded","false");
  $("nav-toggle").setAttribute("aria-label","Open navigation menu");
  if(navHadFocus&&window.innerWidth<=650)$("nav-toggle").focus({preventScroll:true});
}
$("primary-nav").addEventListener("click",e=>{if(e.target.closest("a"))closeNavigation();});
document.querySelector(".top").addEventListener("keydown",e=>{
  if(e.key==="Escape"){closeNavigation();$("nav-toggle").focus();}
});
$("close-dialog").addEventListener("click",()=>$("player-dialog").close());window.addEventListener("hashchange",route);route();
