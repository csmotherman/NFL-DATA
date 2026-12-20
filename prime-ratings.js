/* Season-to-date ratings derived from the independently refreshed nflverse EPA table. */
"use strict";
(function(root){
  const TEAMS={
    ARI:["Arizona","Cardinals","NFC"],ATL:["Atlanta","Falcons","NFC"],BAL:["Baltimore","Ravens","AFC"],BUF:["Buffalo","Bills","AFC"],
    CAR:["Carolina","Panthers","NFC"],CHI:["Chicago","Bears","NFC"],CIN:["Cincinnati","Bengals","AFC"],CLE:["Cleveland","Browns","AFC"],
    DAL:["Dallas","Cowboys","NFC"],DEN:["Denver","Broncos","AFC"],DET:["Detroit","Lions","NFC"],GB:["Green Bay","Packers","NFC"],
    HOU:["Houston","Texans","AFC"],IND:["Indianapolis","Colts","AFC"],JAX:["Jacksonville","Jaguars","AFC"],KC:["Kansas City","Chiefs","AFC"],
    LA:["Los Angeles","Rams","NFC"],LAC:["Los Angeles","Chargers","AFC"],LV:["Las Vegas","Raiders","AFC"],MIA:["Miami","Dolphins","AFC"],
    MIN:["Minnesota","Vikings","NFC"],NE:["New England","Patriots","AFC"],NO:["New Orleans","Saints","NFC"],NYG:["New York","Giants","NFC"],
    NYJ:["New York","Jets","AFC"],PHI:["Philadelphia","Eagles","NFC"],PIT:["Pittsburgh","Steelers","AFC"],SEA:["Seattle","Seahawks","NFC"],
    SF:["San Francisco","49ers","NFC"],TB:["Tampa Bay","Buccaneers","NFC"],TEN:["Tennessee","Titans","AFC"],WAS:["Washington","Commanders","NFC"]
  };
  const COMPONENTS=["play","pass","rush"];
  const METRICS=["overall","offense","defense","passOff","rushOff","passDef","rushDef"];
  const mean=xs=>xs.reduce((a,b)=>a+b,0)/xs.length;
  const offKey=c=>"adj_off_epa_per_"+c, defKey=c=>"adj_def_epa_per_"+c+"_allowed";
  function parseRatings(csv){
    // Numeric NFL export has no embedded commas or multiline fields.
    const lines=csv.replace(/^\uFEFF/,"").trim().split(/\r?\n/);
    const headers=lines.shift().split(",");
    const required=["season","team","games",...COMPONENTS.flatMap(c=>[offKey(c),defKey(c)])];
    if(required.some(h=>!headers.includes(h))||new Set(headers).size!==headers.length)throw Error("Invalid ratings data schema.");
    const rows=lines.filter(l=>l.trim()).map(line=>{
      const cols=line.split(",");
      if(cols.length!==headers.length)throw Error("Malformed ratings row.");
      const r=Object.fromEntries(headers.map((h,i)=>[h,cols[i].trim()]));
      if(!Object.hasOwn(TEAMS,r.team))throw Error("Unknown NFL team: "+r.team);
      for(const key of required.filter(h=>h!=="team")){
        if(r[key]===""||!Number.isFinite(Number(r[key])))throw Error("Missing rating for "+r.team+".");
        r[key]=Number(r[key]);
      }
      if(!Number.isInteger(r.season)||r.season<2000||!Number.isInteger(r.games)||r.games<1||r.games>22)throw Error("Invalid season or games.");
      return r;
    });
    if(rows.length!==32||new Set(rows.map(r=>r.team)).size!==32||new Set(rows.map(r=>r.season)).size!==1)throw Error("Incomplete or mixed-season NFL ratings; no partial ranking published.");
    // The source fits two penalized effects around a common play-weighted mean.
    // Center each split on the mean of its 32 offense and 32 defense estimates;
    // no second field-position correction is applied to already state-adjusted EPA.
    const baseline=Object.fromEntries(COMPONENTS.map(c=>[c,mean(rows.flatMap(r=>[r[offKey(c)],r[defKey(c)]]))]));
    const ratings=rows.map(r=>{
      const off=c=>100*(r[offKey(c)]-baseline[c]);
      const def=c=>100*(baseline[c]-r[defKey(c)]);
      const offense=off("play"),defense=def("play");
      return {team:r.team,season:r.season,games:r.games,offense,defense,overall:offense+defense,
        passOff:off("pass"),rushOff:off("rush"),passDef:def("pass"),rushDef:def("rush")};
    });
    for(const metric of METRICS){
      [...ratings].sort((a,b)=>b[metric]-a[metric]||a.team.localeCompare(b.team)).forEach((r,i)=>{r[metric+"Rank"]=i+1;});
    }
    return {season:rows[0].season,ratings,baseline};
  }
  function sortedRatings(rows,key="overall",direction="desc",query="",conference=""){
    const q=query.trim().toLowerCase();
    return rows.filter(r=>(!conference||TEAMS[r.team][2]===conference)&&
      [r.team,...TEAMS[r.team]].join(" ").toLowerCase().includes(q))
      .sort((a,b)=>{
        const d=key==="team"?TEAMS[a.team][0].localeCompare(TEAMS[b.team][0])||TEAMS[a.team][1].localeCompare(TEAMS[b.team][1]):a[key]-b[key];
        return (direction==="asc"?d:-d)||a.overallRank-b.overallRank;
      });
  }
  const signed=v=>(Math.abs(v)<.05?"0.0":(v>0?"+":"")+v.toFixed(1));
  async function fetchRatings(){
    const r=await fetch("outputs/team_stats.csv",{cache:"no-store"});
    if(!r.ok)throw Error("Ratings data unavailable ("+r.status+").");
    return parseRatings(await r.text());
  }
  function mount(container,ui){
    const {el,box,add,pageHead,control,logo,button}=ui;
    const header=pageHead("NFL TEAM EFFICIENCY","Team ratings","Opponent- and field-position-adjusted performance. Higher is better for every rating.");
    container.append(header);
    const content=box("ratings-content");
    container.append(content);
    let request=0;
    async function load(){
      const id=++request;
      content.replaceChildren(el("div","Loading team ratings…","loading"));
      try{
        const data=await fetchRatings();
        if(id!==request)return;
        const stamp=render(data);
        // The report is optional: rankings remain usable if its metadata is unavailable.
        fetch("outputs/model_report.json",{cache:"no-store"}).then(r=>r.ok?r.json():null).then(report=>{
          if(id!==request||!report||Number(report.current_season)!==data.season)return;
          const published=new Date(report.generated_at_utc);
          if(!Number.isFinite(published.getTime()))return;
          stamp.textContent="Updated "+new Intl.DateTimeFormat("en-US",{month:"short",day:"numeric",year:"numeric",timeZone:"America/Detroit"}).format(published)+" · "+stamp.textContent;
        }).catch(()=>{});
      }catch(error){
        if(id!==request)return;
        content.replaceChildren(box("error",el("p",error.message),button("Retry",load)));
      }
    }
    function render(data){
      const {ratings,season}=data;
      const leader=(label,metric)=>{
        const r=ratings.find(x=>x[metric+"Rank"]===1);
        return box("ratings-leader",el("span",label,"kpi-label"),
          box("ratings-leader-main",logo(r.team),box("",el("strong",TEAMS[r.team][1]),el("span",signed(r[metric]),"ratings-leader-value"))));
      };
      const [conferenceLabel,conference]=control("Conference","select",[["","All conferences"],["AFC","AFC"],["NFC","NFC"]]);
      const [sortLabel,sort]=control("Sort by","select",[["overall","Overall"],["offense","Offense"],["defense","Defense"],["games","Games played"],["team","Team"],["passOff","Pass offense"],["rushOff","Rush offense"],["passDef","Pass defense"],["rushDef","Rush defense"]]);
      const [searchLabel,search]=control("Search teams","input","City, team or abbreviation");
      searchLabel.classList.add("grow");
      const toggle=el("input");toggle.type="checkbox";
      const toggleLabel=add(el("label",undefined,"filter-check"),toggle,el("span","Pass/run splits"));
      const table=el("table",undefined,"ratings-table");table.setAttribute("aria-label","NFL team ratings");
      const tableHead=el("thead"),body=el("tbody");
      table.append(tableHead,body);
      const wrap=box("tablewrap ratings-wrap",table);wrap.tabIndex=0;wrap.setAttribute("role","region");wrap.setAttribute("aria-label","Scrollable team ratings table");
      const count=el("span");
      let key="overall",direction="desc";
      const columns=[
        ["overallRank","RK","Overall rank"],["team","Team","Team name"],["games","GP","Games played"],
        ["overall","OVR","Overall rating"],["offense","OFF","Offense rating"],["defense","DEF","Defense rating"],
        ["passOff","Pass OFF","Pass offense rating"],["rushOff","Rush OFF","Rush offense rating"],["passDef","Pass DEF","Pass defense rating"],["rushDef","Rush DEF","Rush defense rating"]
      ];
      const setSort=(k,fromHeader=false)=>{
        if(fromHeader&&key===k)direction=direction==="desc"?"asc":"desc";
        else {key=k;direction=k==="team"||k==="overallRank"?"asc":"desc";}
        sort.value=k==="overallRank"?"overall":k;
        if(METRICS.slice(3).includes(k))toggle.checked=true;
        draw();
        if(fromHeader)tableHead.querySelector('button[data-sort="'+k+'"]')?.focus({preventScroll:true});
      };
      const ratingCell=(value,rank,overall)=>{const td=el("td",undefined,"rating-stat"+(overall?" rating-overall":""));
        td.append(el("span",signed(value),"rating-value "+(value>=.05?"rating-positive":value<=-.05?"rating-negative":"rating-neutral")),
          el("small","#"+rank,"rating-subrank"));
        return td;
      };
      function draw(){
        const active=toggle.checked?columns:columns.slice(0,6);
        table.classList.toggle("ratings-expanded",toggle.checked);
        const row=el("tr");
        for(const [k,label,description] of active){
          const th=el("th");
          th.scope="col";th.title=description;
          if(key===k)th.setAttribute("aria-sort",direction==="desc"?"descending":"ascending");
          const b=button(label+(key===k?(direction==="desc"?" ↓":" ↑"):""),()=>setSort(k,true),"ratings-sort");
          b.setAttribute("aria-label","Sort by "+description);b.dataset.sort=k;
          th.append(b);row.append(th);
        }
        tableHead.replaceChildren(row);
        const shown=sortedRatings(ratings,key,direction,search.value,conference.value);
        body.replaceChildren(...shown.map(r=>{
          const tr=el("tr"),t=TEAMS[r.team];
          const teamCell=add(el("td"),box("ratings-team",logo(r.team),box("",el("strong",t[1]),el("span",t[0]+" · "+t[2],"ratings-city"))));
          tr.append(el("td",r.overallRank,"ratings-rank"),teamCell,el("td",r.games,"ratings-games"));
          for(const [metric] of active.slice(3))tr.append(ratingCell(r[metric],r[metric+"Rank"],metric==="overall"));
          return tr;
        }));
        if(!shown.length){const td=el("td","No teams match these filters.","empty");td.colSpan=active.length;body.append(add(el("tr"),td));}
        count.textContent=shown.length+" of 32 teams · Overall rank remains league-wide";
      }
      conference.addEventListener("change",draw);search.addEventListener("input",draw);
      sort.addEventListener("change",()=>setSort(sort.value));toggle.addEventListener("change",()=>{
        if(!toggle.checked&&METRICS.slice(3).includes(key)){key="overall";direction="desc";sort.value=key;}
        draw();
      });
      const info=el("details",undefined,"ratings-method");info.append(el("summary","How ratings are calculated"),el("p","Expected points added (EPA) measures the change in expected points from the state before each play to the state after it, including field position, down and distance. The source uses a play-weighted ridge regression to separate each offense from the defenses it faced. That adjustment is based on all completed games available in the current season."),el("p","OFF = 100 × (adjusted offensive EPA/play − league reference). DEF = 100 × (league reference − adjusted EPA allowed/play). OVR = OFF + DEF. The reference is the mean of the published adjusted offense and defense estimates. Pass/run splits use the same method per dropback or carry."),el("p","Ratings measure scrimmage efficiency, not predicted point spreads. Special teams, separate home-field effects and the CFB-specific drive model are not included. Field position is already incorporated in EPA; applying a second correction would double-count it."));
      const stamp=el("span","Completed games · "+Math.min(...ratings.map(r=>r.games))+"–"+Math.max(...ratings.map(r=>r.games))+" GP","small");
      content.replaceChildren(
        box("ratings-summary",leader("Best overall","overall"),leader("Best offense","offense"),leader("Best defense","defense")),
        box("ratings-heading",box("",el("h2",season+" NFL ratings"),el("p","EPA per 100 plays relative to league average · 0 = average","small")),stamp),
        box("filters ratings-filters",searchLabel,conferenceLabel,sortLabel,toggleLabel),wrap,box("table-footer",count),info);
      draw();
      return stamp;
    }
    load();
  }
  const api={parseRatings,sortedRatings,mount};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  else root.PrimeRatings=api;
})(typeof window!=="undefined"?window:globalThis);
