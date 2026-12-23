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
    rankRows(ratings);
    return {season:rows[0].season,ratings,baseline};
  }
  function rankRows(rows){
    for(const metric of METRICS){
      rows.forEach(r=>{r[metric+"Rank"]=null;});
      rows.filter(r=>Number.isFinite(r[metric])).sort((a,b)=>b[metric]-a[metric]||a.team.localeCompare(b.team))
        .forEach((r,i)=>{r[metric+"Rank"]=i+1;});
    }
    return rows;
  }
  function parseHistory(data){
    if(data?.schema!=="prime-team-ratings-history-v1"||!Number.isInteger(data.season)||!Array.isArray(data.weeks)||!data.weeks.length)throw Error("Invalid weekly ratings history.");
    let previousGames=0;
    const weeks=data.weeks.map((w,i)=>{
      if(w.week!==i+1||![w.scheduledGames,w.finalGames,w.ratedGames,w.cumulativeGames].every(Number.isInteger)||
        w.ratedGames<1||w.ratedGames>w.finalGames||w.finalGames>w.scheduledGames||w.cumulativeGames!==previousGames+w.ratedGames||
        typeof w.weeklyOpponentAdjusted!=="boolean"||w.weeklyOpponentAdjusted!==(i>0))throw Error("Invalid weekly game coverage.");
      previousGames=w.cumulativeGames;
      const validate=(source,weekly)=>{
        if(!Array.isArray(source)||source.length!==32||new Set(source.map(r=>r.team)).size!==32)throw Error("Incomplete weekly team rows.");
        const rows=source.map(r=>{
          if(!Object.hasOwn(TEAMS,r.team)||!Number.isInteger(r.games)||r.games<0||r.games>(weekly?1:w.week))throw Error("Invalid weekly team row.");
          if(weekly){
            if(!["played","bye","pending_stats","not_played"].includes(r.status)||(r.status==="played")!==(r.games===1))throw Error("Invalid weekly status.");
            if(r.status!=="bye"&&(!Object.hasOwn(TEAMS,r.opponent)||typeof r.home!=="boolean"))throw Error("Invalid weekly opponent.");
            if(r.games===1&&(![r.pointsFor,r.pointsAgainst,r.offPlays,r.defPlays].every(Number.isInteger)||Math.min(r.pointsFor,r.pointsAgainst)<0||
              Math.min(r.offPlays,r.defPlays)<1||typeof r.opponentAdjusted!=="boolean"||![r.rawOff,r.rawDef].every(Number.isFinite)))throw Error("Invalid actual game statistics.");
          }else if(r.games===0&&r.status!=="no_data")throw Error("Missing cumulative team statistics.");
          if(r.games>0){
            if(!METRICS.every(k=>Number.isFinite(r[k]))||Math.abs(r.overall-r.offense-r.defense)>1e-6)throw Error("Invalid historical rating.");
          }else if(METRICS.some(k=>r[k]!==undefined&&r[k]!==null))throw Error("Unplayed team cannot have a performance rating.");
          return {...r,season:data.season};
        });
        if(rows.reduce((sum,r)=>sum+r.games,0)!==2*(weekly?w.ratedGames:w.cumulativeGames))throw Error("Weekly games do not reconcile.");
        if(weekly){
          const byTeam=Object.fromEntries(rows.map(r=>[r.team,r]));
          for(const r of rows.filter(x=>x.games===1)){
            const opp=byTeam[r.opponent];
            if(!opp||opp.opponent!==r.team||opp.games!==1||opp.pointsFor!==r.pointsAgainst||opp.pointsAgainst!==r.pointsFor||
              opp.offPlays!==r.defPlays||opp.defPlays!==r.offPlays||Math.abs(opp.rawOff-r.rawDef)>1e-9||Math.abs(opp.rawDef-r.rawOff)>1e-9)
              throw Error("Weekly opponent statistics do not reconcile.");
          }
        }
        return rankRows(rows);
      };
      return {...w,cumulative:validate(w.cumulative,false),weekly:validate(w.weekly,true)};
    });
    return {...data,weeks};
  }
  function sortedRatings(rows,key="overall",direction="desc",query="",conference=""){
    const q=query.trim().toLowerCase();
    return rows.filter(r=>(!conference||TEAMS[r.team][2]===conference)&&
      [r.team,...TEAMS[r.team]].join(" ").toLowerCase().includes(q))
      .sort((a,b)=>{
        if(key==="team"){
          const d=TEAMS[a.team][0].localeCompare(TEAMS[b.team][0])||TEAMS[a.team][1].localeCompare(TEAMS[b.team][1]);
          return direction==="asc"?d:-d;
        }
        const fa=Number.isFinite(a[key]),fb=Number.isFinite(b[key]);
        if(fa!==fb)return fa?-1:1;
        const d=fa?a[key]-b[key]:0;
        return (direction==="asc"?d:-d)||(a.overallRank??99)-(b.overallRank??99)||a.team.localeCompare(b.team);
      });
  }
  const signed=v=>!Number.isFinite(v)?"—":(Math.abs(v)<.05?"0.0":(v>0?"+":"")+v.toFixed(1));
  async function fetchRatings(){
    // Historical data is atomic and self-contained. Do not use current season
    // aggregates to fabricate missing weeks if the history export is unavailable.
    try{
      const r=await fetch("outputs/team_ratings_history.json",{cache:"no-store"});
      if(!r.ok)throw Error("Historical stats unavailable ("+r.status+").");
      return parseHistory(await r.json());
    }catch(error){
      const r=await fetch("outputs/team_stats.csv",{cache:"no-store"});
      if(!r.ok)throw Error("Ratings data unavailable ("+r.status+").");
      return {...parseRatings(await r.text()),historyUnavailable:true};
    }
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
        render(data);
      }catch(error){
        if(id!==request)return;
        content.replaceChildren(box("error",el("p",error.message),button("Retry",load)));
      }
    }
    function render(data){
      const {season}=data;
      const history=data.weeks||[];
      let selected=history.at(-1)||null,mode="cumulative",ratings=selected?selected.cumulative:data.ratings;
      const summary=box("ratings-summary");
      const leader=(label,metric)=>{
        const r=ratings.find(x=>x[metric+"Rank"]===1);
        return box("ratings-leader",el("span",label,"kpi-label"),
          r?box("ratings-leader-main",logo(r.team),box("",el("strong",TEAMS[r.team][1]),el("span",signed(r[metric]),"ratings-leader-value"))):el("p","No rated games"));
      };
      const [weekLabel,weekSelect]=control("Week","select",history.map(w=>[String(w.week),"Week "+w.week+(w.ratedGames<w.scheduledGames?" · Partial":"")]).reverse());
      const [modeLabel,view]=control("Rating period","select",[["cumulative","Season through week"],["weekly","Week only"]]);
      const prev=button("‹",()=>changeWeek(-1),"btn ratings-arrow"),next=button("›",()=>changeWeek(1),"btn ratings-arrow");
      prev.setAttribute("aria-label","Previous week");next.setAttribute("aria-label","Next week");
      const period=box("ratings-period",weekLabel,box("ratings-week-arrows",prev,next),modeLabel);
      const [conferenceLabel,conference]=control("Conference","select",[["","All conferences"],["AFC","AFC"],["NFC","NFC"]]);
      const [sortLabel,sort]=control("Sort by","select",[["overall","Overall"],["offense","Offense"],["defense","Defense"],["games","Games played"],["team","Team"],["passOff","Pass offense"],["rushOff","Rush offense"],["passDef","Pass defense"],["rushDef","Rush defense"]]);
      const [searchLabel,search]=control("Search teams","input","City, team or abbreviation");
      searchLabel.classList.add("grow");
      const toggle=el("input");toggle.type="checkbox";
      const toggleLabel=add(el("label",undefined,"filter-check"),toggle,el("span","Advanced splits"));
      const table=el("table",undefined,"ratings-table");table.setAttribute("aria-label","NFL team ratings");
      const tableHead=el("thead"),body=el("tbody");
      table.append(tableHead,body);
      const wrap=box("tablewrap ratings-wrap",table);wrap.tabIndex=0;wrap.setAttribute("role","region");wrap.setAttribute("aria-label","Scrollable team ratings table");
      const count=el("span"),title=el("h2"),subtitle=el("p","","small"),stamp=el("span","","small"),coverage=el("p","","ratings-coverage");
      let key="overall",direction="desc";
      const columns=[
        ["overallRank","RK","Overall rank"],["team","Team","Team name"],["games","GP","Games played"],
        ["overall","OVR","Overall rating"],["offense","OFF","Offense rating"],["defense","DEF","Defense rating"],
        ["passOff","Pass OFF","Pass offense rating"],["rushOff","Rush OFF","Rush offense rating"],["passDef","Pass DEF","Pass defense rating"],["rushDef","Rush DEF","Rush defense rating"]
      ];
      const rawColumns=[["rawOff","Raw OFF","Actual offensive EPA/play"],["rawDef","Raw DEF","Actual defensive EPA allowed/play"],["offPlays","OFF plays","Offensive plays"],["defPlays","DEF plays","Defensive plays"]];
      const setSort=(k,fromHeader=false)=>{
        if(fromHeader&&key===k)direction=direction==="desc"?"asc":"desc";
        else {key=k;direction=["team","overallRank","rawDef"].includes(k)?"asc":"desc";}
        sort.value=k==="overallRank"?"overall":k;
        if(METRICS.slice(3).includes(k)||rawColumns.some(c=>c[0]===k))toggle.checked=true;
        draw();
        if(fromHeader)tableHead.querySelector('button[data-sort="'+k+'"]')?.focus({preventScroll:true});
      };
      const ratingCell=(value,rank,overall)=>{const td=el("td",undefined,"rating-stat"+(overall?" rating-overall":""));
        td.append(el("span",signed(value),"rating-value "+(!Number.isFinite(value)?"rating-neutral":value>=.05?"rating-positive":value<=-.05?"rating-negative":"rating-neutral")),
          el("small",Number.isInteger(rank)?"#"+rank:"","rating-subrank"));
        return td;
      };
      function changeWeek(delta){
        const w=history.find(x=>x.week===selected.week+delta);
        if(w){weekSelect.value=String(w.week);updatePeriod();}
      }
      function updatePeriod(){
        if(selected){
          selected=history.find(w=>w.week===Number(weekSelect.value))||history.at(-1);
          const oldMode=mode;mode=view.value;
          ratings=selected[mode];
          prev.disabled=selected.week===history[0].week;next.disabled=selected.week===history.at(-1).week;
          if(oldMode!==mode){
            // Raw EPA columns are only meaningful for single-week statistics.
            [...sort.options].filter(o=>rawColumns.some(c=>c[0]===o.value)).forEach(o=>o.remove());
            if(mode==="weekly")for(const [v,label] of rawColumns){const o=el("option",label);o.value=v;sort.append(o);}
            if(mode!=="weekly"&&rawColumns.some(c=>c[0]===key)){key="overall";direction="desc";}
            sort.value=key==="overallRank"?"overall":key;
          }
          title.textContent=season+" NFL · Week "+selected.week+(mode==="weekly"?" performance":" ratings");
          subtitle.textContent=mode==="weekly"?"Actual game performance · EPA per 100 plays above opponent expectation":"Season-to-date · EPA per 100 plays relative to league average";
          stamp.textContent=selected.ratedGames+"/"+selected.scheduledGames+" games with stats · "+selected.cumulativeGames+" games through week";
          coverage.textContent=selected.ratedGames<selected.scheduledGames?
            "Partial week: "+selected.finalGames+" of "+selected.scheduledGames+" games are final; "+(selected.finalGames-selected.ratedGames)+" final games await stats. Unplayed or missing games are not included.":
            "All "+selected.ratedGames+" scheduled games are included.";
          if(mode==="weekly")coverage.textContent+=" "+(selected.weeklyOpponentAdjusted?"Opponent strength is estimated using only earlier weeks; a team with no prior data uses the league mean.":"Week 1 has no earlier current-season opponent estimates; opponent adjustment is not applied.");
          if(mode==="weekly"&&!selected.weeklyOpponentAdjusted)subtitle.textContent="Actual game performance · EPA per 100 plays above Week 1 average";
        }else{
          title.textContent=season+" NFL ratings";subtitle.textContent="EPA per 100 plays relative to league average · 0 = average";
          stamp.textContent="Latest published snapshot";
          coverage.textContent="Historical week data is unavailable. Showing the current ratings only.";
        }
        summary.replaceChildren(leader("Best overall","overall"),leader("Best offense","offense"),leader("Best defense","defense"));
        draw();
      }
      function draw(){
        const active=toggle.checked?[...columns,...(mode==="weekly"?rawColumns:[])]:columns.slice(0,6);
        table.classList.toggle("ratings-expanded",toggle.checked);
        const row=el("tr");
        for(const [k,label,description] of active){
          const th=el("th");th.scope="col";th.title=description;
          if(key===k)th.setAttribute("aria-sort",direction==="desc"?"descending":"ascending");
          const b=button(label+(key===k?(direction==="desc"?" ↓":" ↑"):""),()=>setSort(k,true),"ratings-sort");
          b.setAttribute("aria-label","Sort by "+description);b.dataset.sort=k;
          th.append(b);row.append(th);
        }
        tableHead.replaceChildren(row);
        const shown=sortedRatings(ratings,key,direction,search.value,conference.value);
        body.replaceChildren(...shown.map(r=>{
          const tr=el("tr"),t=TEAMS[r.team];
          let detail;
          if(mode==="weekly"){
            const matchup=r.opponent?(r.home?"vs ":"@ ")+r.opponent:"";
            if(r.status==="played"){
              const outcome=r.pointsFor>r.pointsAgainst?"W ":r.pointsFor<r.pointsAgainst?"L ":"T ";
              detail=matchup+" · "+outcome+r.pointsFor+"–"+r.pointsAgainst;
            }else detail=r.status==="bye"?"Bye":matchup+" · "+(r.status==="pending_stats"?"Stats pending":"Not played");
          }else detail=r.games===0?"No games with stats":t[0]+" · "+t[2];
          const teamCell=add(el("td"),box("ratings-team",logo(r.team),box("",el("strong",t[1]),el("span",detail,mode==="weekly"?"ratings-result":"ratings-city"))));
          tr.append(el("td",r.overallRank??"—","ratings-rank"),teamCell,el("td",r.games,"ratings-games"));
          for(const [metric] of active.slice(3)){
            if(rawColumns.some(c=>c[0]===metric)){
              const value=r[metric];
              tr.append(el("td",Number.isFinite(value)?(metric==="rawOff"||metric==="rawDef"?value.toFixed(3):String(value)):"—","rating-stat"));
            }else tr.append(ratingCell(r[metric],r[metric+"Rank"],metric==="overall"));
          }
          if(mode==="weekly"&&r.games===0)tr.classList.add("ratings-unplayed");
          return tr;
        }));
        if(!shown.length){const td=el("td","No teams match these filters.","empty");td.colSpan=active.length;body.append(add(el("tr"),td));}
        count.textContent=shown.length+" of 32 teams · "+(mode==="weekly"?ratings.filter(r=>r.games===1).length+" teams ranked; byes and missing data unranked":ratings.filter(r=>r.games>0).length+" teams ranked league-wide");
      }
      conference.addEventListener("change",draw);search.addEventListener("input",draw);
      weekSelect.addEventListener("change",updatePeriod);view.addEventListener("change",updatePeriod);
      sort.addEventListener("change",()=>setSort(sort.value));toggle.addEventListener("change",()=>{
        if(!toggle.checked&&(METRICS.slice(3).includes(key)||rawColumns.some(c=>c[0]===key))){key="overall";direction="desc";sort.value=key;}
        draw();
      });
      const info=el("details",undefined,"ratings-method");info.append(el("summary","How ratings are calculated"),el("p","EPA measures the change in expected points during every play, including field position, down and distance. Season-through-week ratings refit the published play-weighted opponent-adjusted ridge model on only the completed games with data through that selected week. Later games are never used."),el("p","Week-only ratings use actual EPA for that game. Offensive performance = 100 × (actual EPA/play − opposing defense's expected EPA allowed/play). Defensive performance = 100 × (opposing offense's expected EPA/play − actual EPA allowed/play). Opponent estimates use weeks strictly before the selected game. Week 1 uses its play-weighted league mean instead, since no earlier season games exist. OVR = OFF + DEF. Pass/run splits use dropbacks or carries; raw DEF is EPA allowed, so lower is better."),el("p","These are descriptive scrimmage-efficiency ratings, not projected point spreads. They do not separately model special teams or home-field advantage. Historical snapshots are rebuilt from available source records, not archived as-published releases."));
      content.replaceChildren(...(history.length?[period]:[]),summary,box("ratings-heading",box("",title,subtitle),stamp),coverage,
        box("filters ratings-filters",searchLabel,conferenceLabel,sortLabel,toggleLabel),wrap,box("table-footer",count),info);
      if(selected)weekSelect.value=String(selected.week);
      updatePeriod();
    }
    load();
  }
  const api={parseRatings,parseHistory,sortedRatings,mount};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  else root.PrimeRatings=api;
})(typeof window!=="undefined"?window:globalThis);
