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
    const ranges=data.ranges;
    if(!Array.isArray(ranges)||ranges.length!==weeks.length*(weeks.length+1)/2)throw Error("Week-range ratings are unavailable.");
    const seen=new Set();
    for(const r of ranges){
      const {startWeek:a,endWeek:b}=r, key=a+":"+b;
      if(!Number.isInteger(a)||!Number.isInteger(b)||a<1||b<a||b>weeks.length||seen.has(key))throw Error("Invalid week range.");
      seen.add(key);
      const selected=weeks.slice(a-1,b);
      for(const field of ["ratedGames","finalGames","scheduledGames"])
        if(r[field]!==selected.reduce((n,w)=>n+w[field],0))throw Error("Range coverage does not reconcile.");
      if(!Array.isArray(r.ratings)||r.ratings.length!==32||new Set(r.ratings.map(x=>x.team)).size!==32)throw Error("Incomplete range ratings.");
      for(const row of r.ratings){
        row.season=data.season;
        const expected=selected.reduce((n,w)=>n+w.weekly.find(x=>x.team===row.team)?.games,0);
        if(!Object.hasOwn(TEAMS,row.team)||row.games!==expected)throw Error("Range team games do not reconcile.");
        if(row.games>0){
          if(!METRICS.every(k=>Number.isFinite(row[k]))||Math.abs(row.overall-row.offense-row.defense)>1e-6)throw Error("Invalid range rating.");
        }else if(METRICS.some(k=>row[k]!=null))throw Error("Unplayed team cannot have a range rating.");
      }
      rankRows(r.ratings);
    }
    return {...data,weeks,ranges};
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
      let selected=history.at(-1)||null,ratings=selected?selected.cumulative:data.ratings;
      const summary=box("ratings-summary");
      const leader=(label,metric)=>{
        const r=ratings.find(x=>x[metric+"Rank"]===1);
        return box("ratings-leader",el("span",label,"kpi-label"),
          r?box("ratings-leader-main",logo(r.team),box("",el("strong",TEAMS[r.team][1]),el("span",signed(r[metric]),"ratings-leader-value"))):el("p","No rated games"));
      };
      const weekOptions=history.map(w=>[String(w.week),"Week "+w.week+(w.ratedGames<w.scheduledGames?" · Partial":"")]);
      const [startLabel,startSelect]=control("From week","select",weekOptions);
      const [endLabel,endSelect]=control("Through week","select",weekOptions);
      const period=box("ratings-period",startLabel,endLabel);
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
      const setSort=(k,fromHeader=false)=>{
        if(fromHeader&&key===k)direction=direction==="desc"?"asc":"desc";
        else {key=k;direction=["team","overallRank","rawDef"].includes(k)?"asc":"desc";}
        sort.value=k==="overallRank"?"overall":k;
        if(METRICS.slice(3).includes(k))toggle.checked=true;
        draw();
        if(fromHeader)tableHead.querySelector('button[data-sort="'+k+'"]')?.focus({preventScroll:true});
      };
      const ratingCell=(value,rank,overall)=>{const td=el("td",undefined,"rating-stat"+(overall?" rating-overall":""));
        td.append(el("span",signed(value),"rating-value "+(!Number.isFinite(value)?"rating-neutral":value>=.05?"rating-positive":value<=-.05?"rating-negative":"rating-neutral")),
          el("small",Number.isInteger(rank)?"#"+rank:"","rating-subrank"));
        return td;
      };
      function updatePeriod(){
        if(selected){
          const start=Number(startSelect.value),end=Number(endSelect.value);
          selected=data.ranges.find(r=>r.startWeek===start&&r.endWeek===end);
          if(!selected)throw Error("Selected week range is unavailable.");
          ratings=selected.ratings;
          for(const option of startSelect.options)option.disabled=Number(option.value)>end;
          for(const option of endSelect.options)option.disabled=Number(option.value)<start;
          title.textContent=season+" NFL · "+(start===end?"Week "+start:"Weeks "+start+"–"+end)+" ratings";
          subtitle.textContent="Selected games only · Opponent-adjusted EPA per 100 plays relative to league average";
          stamp.textContent=selected.ratedGames+"/"+selected.scheduledGames+" games with stats in selected range";
          coverage.textContent=selected.ratedGames<selected.scheduledGames?
            "Partial coverage: "+selected.finalGames+" of "+selected.scheduledGames+" games are final; "+(selected.finalGames-selected.ratedGames)+" final games await stats. Unplayed or missing games are excluded.":
            "All "+selected.ratedGames+" scheduled games in this range are included.";
        }else{
          title.textContent=season+" NFL ratings";subtitle.textContent="EPA per 100 plays relative to league average · 0 = average";
          stamp.textContent="Latest published snapshot";
          coverage.textContent="Historical week data is unavailable. Showing the current ratings only.";
        }
        summary.replaceChildren(leader("Best overall","overall"),leader("Best offense","offense"),leader("Best defense","defense"));
        draw();
      }
      function draw(){
        const active=toggle.checked?columns:columns.slice(0,6);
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
          const detail=r.games===0?"No games with stats":t[0]+" · "+t[2];
          const teamCell=add(el("td"),box("ratings-team",logo(r.team),box("",el("strong",t[1]),el("span",detail,"ratings-city"))));
          tr.append(el("td",r.overallRank??"—","ratings-rank"),teamCell,el("td",r.games,"ratings-games"));
          for(const [metric] of active.slice(3)){
            tr.append(ratingCell(r[metric],r[metric+"Rank"],metric==="overall"));
          }
          if(r.games===0)tr.classList.add("ratings-unplayed");
          return tr;
        }));
        if(!shown.length){const td=el("td","No teams match these filters.","empty");td.colSpan=active.length;body.append(add(el("tr"),td));}
        count.textContent=shown.length+" of 32 teams · "+ratings.filter(r=>r.games>0).length+" teams ranked; byes and missing data unranked";
      }
      conference.addEventListener("change",draw);search.addEventListener("input",draw);
      startSelect.addEventListener("change",updatePeriod);endSelect.addEventListener("change",updatePeriod);
      sort.addEventListener("change",()=>setSort(sort.value));toggle.addEventListener("change",()=>{
        if(!toggle.checked&&METRICS.slice(3).includes(key)){key="overall";direction="desc";sort.value=key;}
        draw();
      });
      const info=el("details",undefined,"ratings-method");info.append(el("summary","How ratings are calculated"),el("p","Choose an inclusive start and end week. The default is Week 1 through the latest week with published game statistics. Each selection refits the play-weighted opponent-adjusted model using only actual completed games with data inside that range. Ratings are not averages or differences of season snapshots; games outside the range never enter the fit. A single-week selection uses the same model with a smaller sample, so interpret it cautiously."),el("p","EPA includes field position, down and distance. OFF measures offensive EPA above the selected sample's league baseline; DEF measures EPA prevented below that baseline. Values are per 100 plays, higher is better, and OVR = OFF + DEF. Pass/run splits use dropbacks or carries. Byes and missing games add no observations; teams without games in the selected range remain unranked."),el("p","These describe scrimmage efficiency, not projected point spreads. Special teams and home-field advantage are not separately modeled. Historical ranges are rebuilt from available source records."));
      content.replaceChildren(...(history.length?[period]:[]),summary,box("ratings-heading",box("",title,subtitle),stamp),coverage,
        box("filters ratings-filters",searchLabel,conferenceLabel,sortLabel,toggleLabel),wrap,box("table-footer",count),info);
      if(selected){startSelect.value="1";endSelect.value=String(history.at(-1).week);}
      updatePeriod();
    }
    load();
  }
  const api={parseRatings,parseHistory,sortedRatings,mount};
  if(typeof module!=="undefined"&&module.exports)module.exports=api;
  else root.PrimeRatings=api;
})(typeof window!=="undefined"?window:globalThis);
