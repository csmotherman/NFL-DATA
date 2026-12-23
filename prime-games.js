/* Current matchup slate, refreshed by the production data pipeline. */
"use strict";
(function(root){
  const TEAMS=new Set('ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS'.split(' '));
  function parseForecast(data){
    if(data?.schema_version!==1||!Number.isInteger(data.season)||!Number.isInteger(data.week)||data.week<1||data.week>22||!Number.isFinite(Date.parse(data.generated_at_utc))||!Array.isArray(data.games)||!data.games.length)throw Error('Current game forecasts are unavailable.');
    const seen=new Set(),teams=new Set();
    for(const g of data.games){
      if(g.season!==data.season||g.week!==data.week||!TEAMS.has(g.home_team)||!TEAMS.has(g.away_team)||g.home_team===g.away_team||g.game_id!==`${g.season}_${String(g.week).padStart(2,'0')}_${g.away_team}_${g.home_team}`||seen.has(g.game_id)||teams.has(g.home_team)||teams.has(g.away_team))throw Error('Mixed or duplicate game forecast slate.');
      if(!/^\d{4}-\d{2}-\d{2}$/.test(g.gameday)||!/^\d{2}:\d{2}$/.test(g.gametime)||!Number.isFinite(Date.parse(g.gameday+'T'+g.gametime+':00Z')))throw Error('Invalid game kickoff.');
      if(![g.model_home_score,g.model_away_score,g.model_total,g.model_home_margin].every(Number.isFinite)||Math.min(g.model_home_score,g.model_away_score)<0||Math.abs(g.model_total-g.model_home_score-g.model_away_score)>1e-5||Math.abs(g.model_home_margin-g.model_home_score+g.model_away_score)>1e-5)throw Error('Invalid game score forecast.');
      seen.add(g.game_id);teams.add(g.home_team);teams.add(g.away_team);
    }
    return {...data,games:[...data.games].sort((a,b)=>(a.gameday+a.gametime).localeCompare(b.gameday+b.gametime)||a.game_id.localeCompare(b.game_id))};
  }
  function mount(container,ui,{page='week',gameId,onLoaded=()=>{}}={}){
    const {el,box,add,pageHead,control,logo,button,link,kpi,names}=ui;
    const number=v=>v.toFixed(1);
    const kickoff=g=>new Intl.DateTimeFormat('en-US',{weekday:'short',month:'short',day:'numeric',timeZone:'UTC'}).format(new Date(g.gameday+'T12:00:00Z'))+' · '+g.gametime+' ET';
    let active=true;
    const content=box('current-games');container.append(content);
    async function load(){
      content.replaceChildren(el('div','Loading current game forecasts…','loading'));
      try{
        const response=await fetch('outputs/team_game_forecasts.json',{cache:'no-store'});
        if(!response.ok)throw Error('Current game forecasts unavailable ('+response.status+').');
        const data=parseForecast(await response.json());
        if(!active)return;
        onLoaded(data);render(data);
      }catch(error){if(active)content.replaceChildren(box('error',el('p',error.message),button('Retry',load)));}
    }
    function render(data){
      const games=data.games;
      const edge=g=>Math.abs(g.model_home_margin)<.05?'Even':(g.model_home_margin>0?g.home_team:g.away_team)+' by '+number(Math.abs(g.model_home_margin));
      const card=g=>{
        const a=link('','#matchup/'+g.game_id,'game-card');a.setAttribute('aria-label',g.away_team+' at '+g.home_team+' matchup');
        const line=(team,score)=>box('team-line',logo(team),el('strong',team),el('span','Projected','muted small'),el('span',number(score),'score'));
        a.append(box('game-top',el('span',kickoff(g)),el('span','WEEK '+data.week,'pill')),line(g.away_team,g.model_away_score),line(g.home_team,g.model_home_score),box('game-bottom',el('span','Total '+number(g.model_total)),el('span',edge(g))));return a;
      };
      const updated=el('p','Updated '+new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',minute:'2-digit',timeZone:'America/Detroit',timeZoneName:'short'}).format(new Date(data.generated_at_utc))+' · Expected scores, not live results.','small forecast-updated');
      if(page==='matchup'){
        const game=gameId?games.find(g=>g.game_id===gameId):games[0];
        if(!game){content.replaceChildren(pageHead('CURRENT MATCHUPS','Matchup not in the current slate','This link belongs to an older week.'),link('View current games →','#week'));return;}
        const [label,select]=control('Choose matchup','select',games.map(g=>[g.game_id,g.away_team+' @ '+g.home_team]));select.value=game.game_id;select.addEventListener('change',()=>location.hash='matchup/'+select.value);
        const heroTeam=(team,score)=>box('hero-team',logo(team,true),el('h2',names[team]),el('strong',number(score),'hero-score'));
        content.replaceChildren(box('breadcrumbs',link('All games','#week',''),el('span','/'),el('span',game.away_team+' @ '+game.home_team)),pageHead(data.season+' SEASON / WEEK '+data.week,names[game.away_team]+' at '+names[game.home_team],kickoff(game),label),updated,box('hero',box('hero-top',el('span','PROJECTED FINAL SCORE'),el('span','Week '+data.week,'pill')),box('scoreboard',heroTeam(game.away_team,game.model_away_score),el('span','AT','hero-vs'),heroTeam(game.home_team,game.model_home_score))),box('kpis',kpi('Projected total',number(game.model_total),'Combined expected points'),kpi('Projected edge',edge(game),'Independent team forecast')),box('panel',el('h2','Forecast details'),el('p',data.limitations),el('p','Play-by-play simulations for Week '+data.week+' have not been published.'),link('View archived simulation research →','/research-preview/')));return;
      }
      const [teamLabel,team]=control('Team','select',[['','All teams'],...[...new Set(games.flatMap(g=>[g.home_team,g.away_team]))].sort().map(t=>[t,t+' · '+names[t]])]);
      const grid=box('game-grid'),count=el('p','','small');
      const draw=()=>{const shown=games.filter(g=>!team.value||g.home_team===team.value||g.away_team===team.value);grid.replaceChildren(...shown.map(card));count.textContent=shown.length+' of '+games.length+' matchups · Week '+data.week;};team.addEventListener('change',draw);
      content.replaceChildren(pageHead(data.season+' SEASON / WEEK '+data.week,page==='dashboard'?'Football intelligence':'This week’s games','Current matchups and projected scores, refreshed from the latest team data.'),updated,box('kpis',kpi('Matchups',games.length,'Week '+data.week+' slate'),kpi('Completed data','Week '+(data.week-1),'Latest completed week used')),box('filters',teamLabel),grid,count,box('panel ratings-promo',el('h2','Team ratings'),el('p','Explore offensive, defensive and overall efficiency across any week range.'),link('View all 32 teams →','#ratings')));draw();
    }
    load();return ()=>{active=false;};
  }
  const api={parseForecast,mount};
  if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.PrimeGames=api;
})(typeof window!=='undefined'?window:globalThis);
