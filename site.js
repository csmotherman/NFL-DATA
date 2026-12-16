(function () {
  'use strict';

  const PATHS = {
    board: 'outputs/latest_betting_board.csv',
    teamStats: 'outputs/team_stats.csv',
    teamState: 'outputs/team_state.csv',
    fantasy: 'outputs/fantasy_leaderboard.csv',
    props: 'outputs/latest_player_props.csv',
    propEdges: 'outputs/latest_player_prop_edges.csv',
    gameHistory: 'outputs/game_bet_history.csv',
    propHistory: 'outputs/prop_bet_history.csv',
    historySummary: 'outputs/bet_history_summary.json',
    modelReport: 'outputs/model_report.json',
    propReport: 'outputs/player_prop_model_report.json',
    propForward: 'outputs/prop_forward_report.json'
  };

  const state = {
    board: [],
    teamStats: [],
    teamState: [],
    fantasy: [],
    fantasyLoading: false,
    fantasyError: false,
    props: [],
    propEdges: [],
    gameHistory: [],
    propHistory: [],
    historySummary: {},
    modelReport: {},
    propReport: {},
    propForward: {},
    historyType: 'games',
    teamForecast: {},
    teamForecastLoading: true,
    portraits: {},
    qbReport: {}
  };

  const $ = (id) => document.getElementById(id);

  function esc(value) {
    return String(value == null ? '' : value)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  function num(value) {
    if (value === null || value === undefined || value === '') return null;
    const n = Number(value);
    return Number.isFinite(n) ? n : null;
  }

  function fmt(value, digits = 1) {
    const n = num(value);
    return n === null ? '—' : n.toFixed(digits);
  }

  function signed(value, digits = 1) {
    const n = num(value);
    if (n === null) return '—';
    return (n > 0 ? '+' : '') + n.toFixed(digits);
  }

  function pct(value, digits = 1) {
    const n = num(value);
    return n === null ? '—' : (n * 100).toFixed(digits) + '%';
  }

  function odds(value) {
    const n = num(value);
    if (n === null) return '—';
    return n > 0 ? '+' + Math.round(n) : String(Math.round(n));
  }

  function titleCase(value) {
    return String(value || '—')
      .replace(/_/g, ' ')
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }

  function dateLabel(value) {
    if (!value) return '—';
    const date = new Date(value + 'T12:00:00');
    if (Number.isNaN(date.getTime())) return value;
    return date.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  }

  function parseCsv(text) {
    text = String(text || '').replace(/^\uFEFF/, '');
    if (!text.trim()) return [];

    const rows = [];
    let row = [];
    let field = '';
    let quoted = false;

    for (let i = 0; i < text.length; i += 1) {
      const char = text[i];

      if (quoted) {
        if (char === '"' && text[i + 1] === '"') {
          field += '"';
          i += 1;
        } else if (char === '"') {
          quoted = false;
        } else {
          field += char;
        }
      } else if (char === '"') {
        quoted = true;
      } else if (char === ',') {
        row.push(field);
        field = '';
      } else if (char === '\n') {
        row.push(field.replace(/\r$/, ''));
        rows.push(row);
        row = [];
        field = '';
      } else {
        field += char;
      }
    }

    if (field.length || row.length) {
      row.push(field.replace(/\r$/, ''));
      rows.push(row);
    }

    const clean = rows.filter((r) => r.some((cell) => String(cell).trim() !== ''));
    if (clean.length < 2) return [];

    const headers = clean.shift().map((h) => h.trim());

    return clean.map((r) => {
      const obj = {};
      headers.forEach((header, index) => {
        obj[header] = r[index] == null ? '' : r[index];
      });
      return obj;
    });
  }

  async function fetchText(path) {
    const response = await fetch(path, { cache: 'no-store' });
    if (!response.ok) throw new Error(path + ' returned ' + response.status);
    return response.text();
  }

  async function fetchCsv(path) {
    try {
      return parseCsv(await fetchText(path));
    } catch (error) {
      console.warn(error.message);
      return [];
    }
  }

  async function fetchJson(path) {
    try {
      return JSON.parse(await fetchText(path));
    } catch (error) {
      console.warn(error.message);
      return {};
    }
  }

  function isFinal(row) {
    return num(row.home_score) !== null && num(row.away_score) !== null;
  }

  function modelMargin(row) {
    const margin = num(row.model_home_margin);
    if (margin === null) return '—';
    const team = margin >= 0 ? row.home_team : row.away_team;
    return team + ' by ' + Math.abs(margin).toFixed(1);
  }

  function marketSpread(row) {
    const line = num(row.spread_line);
    if (line === null) return '—';
    if (line === 0) return 'PK';
    const favorite = line > 0 ? row.home_team : row.away_team;
    return favorite + ' -' + Math.abs(line).toFixed(1);
  }

  function projectedScore(row) {
    const home = num(row.model_home_score);
    const away = num(row.model_away_score);
    if (home === null || away === null) return '—';
    return row.away_team + ' ' + Math.round(away) + ' – ' + row.home_team + ' ' + Math.round(home);
  }

  function finalScore(row) {
    const home = num(row.home_score);
    const away = num(row.away_score);
    if (home === null || away === null) return '—';
    return row.away_team + ' ' + Math.round(away) + ' – ' + row.home_team + ' ' + Math.round(home);
  }

  function statusText(value) {
    const status = String(value || '—').toUpperCase();

    if (status === 'VALIDATED' || status === 'CAUTION') {
      return '<span class="status-text bet">BET</span>';
    }
    if (status === 'WATCH' || status === 'NO BET' || status === 'LEAN' || status === 'OFF') {
      return '<span class="status-text pass">PASS</span>';
    }
    if (status === 'NO LINE') {
      return '<span class="status-text muted">NO LINE</span>';
    }
    if (status === 'NOT_LISTED' || status === 'NOT LISTED') {
      return '<span class="status-text muted">OFF BOARD</span>';
    }

    const muted = status === '—';
    return '<span class="status-text' + (muted ? ' muted' : '') + '">' + esc(status.replace(/_/g, ' ')) + '</span>';
  }

  function isApprovedBet(status) {
    return ['VALIDATED', 'CAUTION'].includes(String(status || '').toUpperCase());
  }

  function spreadBetText(row) {
    if (!isApprovedBet(row.spread_status) || !row.spread_pick) return '—';
    return row.spread_pick + ' ' + signed(row.spread_pick_line, 1);
  }

  function spreadLineForTeam(row, team) {
    const line = num(row.spread_line);
    if (line === null || !team) return null;
    if (String(team) === String(row.home_team)) return -line;
    if (String(team) === String(row.away_team)) return line;
    return null;
  }

  function atsSideText(row) {
    const side = row.spread_candidate_side || row.spread_pick || '';
    if (!side) return '—';
    return side + ' ' + signed(spreadLineForTeam(row, side), 1);
  }

  function totalBetText(row) {
    if (!isApprovedBet(row.total_status) || !row.total_pick) return '—';
    return row.total_pick + ' ' + fmt(row.total_line, 1);
  }

  function betEdgeText(value, status) {
    return isApprovedBet(status) ? pct(value, 1) : '—';
  }

  function betEvText(value, status) {
    return isApprovedBet(status) ? pct(value, 1) : '—';
  }

  function summaryCard(label, value, meta) {
    return '<div class="summary-card">' +
      '<div class="summary-label">' + esc(label) + '</div>' +
      '<div class="summary-value">' + esc(value) + '</div>' +
      '<div class="summary-meta">' + esc(meta || '') + '</div>' +
      '</div>';
  }

  function metricCell(value, rank) {
    const rankNumber = num(rank);
    return '<span class="metric-value">' + esc(signed(value, 3)) + '</span>' +
      '<span class="metric-rank">' + (rankNumber === null ? '—' : '#' + Math.round(rankNumber)) + '</span>';
  }


  function fantasyPosition(value) {
    const position = String(value || '').toUpperCase();
    return position === 'FB' ? 'RB' : position;
  }

  function scheduleAdjustment(value) {
    const n = num(value);
    if (n === null) return '—';
    return (n > 0 ? '+' : '') + (n * 100).toFixed(1) + '%';
  }

  function renderFantasy() {
    const position = $('fantasyPosition').value || 'QB';
    const query = String($('fantasySearch').value || '').trim().toLowerCase();

    let rows = state.fantasy
      .filter((row) => String(row.position || '').toUpperCase() === position)
      .filter((row) => {
        if (!query) return true;
        return String(row.player_name || '').toLowerCase().includes(query) ||
          String(row.team || '').toLowerCase().includes(query);
      })
      .sort((a, b) => {
        const ar = num(a.rank);
        const br = num(b.rank);
        if (ar !== null && br !== null && ar !== br) return ar - br;
        return (num(b.adjusted_fppg) || 0) - (num(a.adjusted_fppg) || 0);
      });

    const allPositionRows = state.fantasy.filter(
      (row) => String(row.position || '').toUpperCase() === position
    );
    const throughWeek = allPositionRows.length ? allPositionRows[0].through_week : null;
    const season = allPositionRows.length ? allPositionRows[0].season : null;

    if (season && throughWeek) {
      $('fantasyWeekLabel').textContent = season + ' · THROUGH WEEK ' + Number(throughWeek);
    } else {
      $('fantasyWeekLabel').textContent = '—';
    }

    if (state.fantasyLoading) {
      $('fantasyCount').textContent = 'Loading current fantasy data…';
    } else if (allPositionRows.length) {
      $('fantasyCount').textContent =
        allPositionRows.length + ' ' + position + 's · ' +
        (throughWeek ? 'through Week ' + Number(throughWeek) : 'current season');
    } else if (state.fantasyError) {
      $('fantasyCount').textContent =
        'Leaderboard will populate from the next scheduled model refresh.';
    } else {
      $('fantasyCount').textContent = 'No fantasy data yet.';
    }

    $('fantasyEmpty').hidden = rows.length > 0 || state.fantasyLoading;
    $('fantasyEmpty').textContent = state.fantasyError
      ? 'Current fallback data could not be loaded. The next scheduled refresh will publish the leaderboard.'
      : 'No fantasy players match these filters.';

    $('fantasyBody').innerHTML = rows.map((row) => {
      return '<tr>' +
        '<td class="number strong" data-sort-value="' + esc(row.rank || '') + '">' + esc(row.rank || '—') + '</td>' +
        '<td><span class="game-main">' + esc(row.player_name || '—') + '</span><span class="game-sub">' + esc(row.position || '') + '</span></td>' +
        '<td>' + esc(row.team || '—') + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.games || '') + '">' + esc(row.games || '—') + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.raw_fppg || '') + '">' + esc(fmt(row.raw_fppg, 2)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.opponent_adjustment_pct || '') + '">' + esc(scheduleAdjustment(row.opponent_adjustment_pct)) + '</td>' +
        '<td class="number strong" data-sort-value="' + esc(row.adjusted_fppg || '') + '">' + esc(fmt(row.adjusted_fppg, 2)) + '</td>' +
        '</tr>';
    }).join('');
  }

  function centeredEffects(effects, counts) {
    let weighted = 0;
    let weight = 0;
    effects.forEach((value, key) => {
      const n = counts.get(key) || 0;
      weighted += value * n;
      weight += n;
    });
    const mean = weight ? weighted / weight : 0;
    const centered = new Map();
    effects.forEach((value, key) => centered.set(key, value - mean));
    return centered;
  }

  function buildFantasyFallback(rows, season) {
    const positions = new Set(['QB', 'RB', 'WR', 'TE']);
    const current = rows.filter((row) => {
      const rowSeason = Number(row.season);
      const position = fantasyPosition(row.position);
      return rowSeason === Number(season) &&
        (!row.season_type || String(row.season_type).toUpperCase() === 'REG') &&
        positions.has(position) &&
        row.team &&
        row.opponent_team &&
        num(row.fantasy_points_ppr) !== null;
    }).map((row) => ({
      player_id: row.player_id || row.player_name,
      player_name: row.player_display_name || row.player_name || row.player_id,
      position: fantasyPosition(row.position),
      team: row.team,
      opponent_team: row.opponent_team,
      week: Number(row.week) || 0,
      game_id: row.game_id || [row.season, row.week, row.team, row.opponent_team].join('_'),
      points: num(row.fantasy_points_ppr) || 0
    }));

    if (!current.length) return [];

    const throughWeek = Math.max(...current.map((row) => row.week));
    const gameGroups = new Map();

    current.forEach((row) => {
      const key = [row.game_id, row.team, row.position].join('|');
      if (!gameGroups.has(key)) {
        gameGroups.set(key, {
          game_id: row.game_id,
          team: row.team,
          opponent_team: row.opponent_team,
          position: row.position,
          points: 0
        });
      }
      gameGroups.get(key).points += row.points;
    });

    const gameRows = Array.from(gameGroups.values());
    const factorMap = new Map();

    positions.forEach((position) => {
      const posRows = gameRows.filter((row) => row.position === position);
      if (!posRows.length) return;

      const leagueMean = posRows.reduce((sum, row) => sum + row.points, 0) / posRows.length;
      if (!(leagueMean > 0)) return;

      const offenseCounts = new Map();
      const defenseCounts = new Map();
      posRows.forEach((row) => {
        offenseCounts.set(row.team, (offenseCounts.get(row.team) || 0) + 1);
        defenseCounts.set(row.opponent_team, (defenseCounts.get(row.opponent_team) || 0) + 1);
      });

      let offense = new Map();
      let defense = new Map();
      offenseCounts.forEach((_, key) => offense.set(key, 0));
      defenseCounts.forEach((_, key) => defense.set(key, 0));

      for (let iteration = 0; iteration < 75; iteration += 1) {
        const oldOffense = offense;
        const oldDefense = defense;

        const offenseBuckets = new Map();
        posRows.forEach((row) => {
          const residual = row.points - leagueMean - (defense.get(row.opponent_team) || 0);
          const bucket = offenseBuckets.get(row.team) || { sum: 0, n: 0 };
          bucket.sum += residual;
          bucket.n += 1;
          offenseBuckets.set(row.team, bucket);
        });

        const newOffense = new Map();
        offenseBuckets.forEach((bucket, team) => {
          const shrink = bucket.n / (bucket.n + 3);
          newOffense.set(team, shrink * (bucket.sum / bucket.n));
        });
        offense = centeredEffects(newOffense, offenseCounts);

        const defenseBuckets = new Map();
        posRows.forEach((row) => {
          const residual = row.points - leagueMean - (offense.get(row.team) || 0);
          const bucket = defenseBuckets.get(row.opponent_team) || { sum: 0, n: 0 };
          bucket.sum += residual;
          bucket.n += 1;
          defenseBuckets.set(row.opponent_team, bucket);
        });

        const newDefense = new Map();
        defenseBuckets.forEach((bucket, team) => {
          const shrink = bucket.n / (bucket.n + 3);
          newDefense.set(team, shrink * (bucket.sum / bucket.n));
        });
        defense = centeredEffects(newDefense, defenseCounts);

        let delta = 0;
        offense.forEach((value, key) => {
          delta = Math.max(delta, Math.abs(value - (oldOffense.get(key) || 0)));
        });
        defense.forEach((value, key) => {
          delta = Math.max(delta, Math.abs(value - (oldDefense.get(key) || 0)));
        });
        if (delta < 1e-8) break;
      }

      posRows.forEach((row) => {
        let expectedAllowed = leagueMean + (defense.get(row.opponent_team) || 0);
        expectedAllowed = Math.max(leagueMean * 0.80, Math.min(leagueMean / 0.80, expectedAllowed));
        const factor = Math.max(0.80, Math.min(1.25, leagueMean / expectedAllowed));
        factorMap.set([row.game_id, row.team, row.position].join('|'), factor);
      });
    });

    const players = new Map();
    current.forEach((row) => {
      const playerKey = [row.player_id, row.position].join('|');
      const factor = factorMap.get([row.game_id, row.team, row.position].join('|')) || 1;
      if (!players.has(playerKey)) {
        players.set(playerKey, {
          player_id: row.player_id,
          player_name: row.player_name,
          position: row.position,
          team: row.team,
          latest_week: row.week,
          games: new Set(),
          raw: 0,
          adjusted: 0,
          factor: 0,
          rows: 0
        });
      }
      const player = players.get(playerKey);
      player.games.add(row.game_id);
      player.raw += row.points;
      player.adjusted += row.points * factor;
      player.factor += factor;
      player.rows += 1;
      if (row.week >= player.latest_week) {
        player.team = row.team;
        player.player_name = row.player_name;
        player.latest_week = row.week;
      }
    });

    const minGames = throughWeek <= 1 ? 1 : 2;
    const built = Array.from(players.values())
      .filter((player) => player.games.size >= minGames)
      .map((player) => {
        const games = player.games.size;
        const raw = player.raw / games;
        const adjusted = player.adjusted / games;
        return {
          season: season,
          through_week: throughWeek,
          position: player.position,
          player_id: player.player_id,
          player_name: player.player_name,
          team: player.team,
          games: games,
          raw_fppg: raw,
          adjusted_fppg: adjusted,
          avg_opponent_factor: player.factor / Math.max(1, player.rows),
          opponent_adjustment_pct: Math.abs(raw) > 1e-12 ? adjusted / raw - 1 : 0
        };
      })
      .filter((row) => row.raw_fppg > 0);

    positions.forEach((position) => {
      built
        .filter((row) => row.position === position)
        .sort((a, b) => b.adjusted_fppg - a.adjusted_fppg || b.raw_fppg - a.raw_fppg)
        .forEach((row, index) => {
          row.rank = index + 1;
        });
    });

    return built;
  }

  async function loadFantasyFallback() {
    if (state.fantasy.length || state.fantasyLoading) return;

    const season = state.board.length
      ? Number(state.board[0].season)
      : new Date().getFullYear();

    state.fantasyLoading = true;
    state.fantasyError = false;
    renderFantasy();

    try {
      const url = 'https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_' + season + '.csv';
      const rows = parseCsv(await fetchText(url));
      state.fantasy = buildFantasyFallback(rows, season);
      state.fantasyError = state.fantasy.length === 0;
    } catch (error) {
      console.warn('Fantasy fallback:', error.message);
      state.fantasyError = true;
    } finally {
      state.fantasyLoading = false;
      renderFantasy();
      renderDashboard();
    }
  }

  function renderStats() {
    const query = String($('statsSearch').value || '').trim().toLowerCase();
    const rows = state.teamStats.filter((row) => {
      return !query || String(row.team || '').toLowerCase().includes(query);
    });

    $('statsCount').textContent = rows.length
      ? rows.length + ' teams · current season'
      : 'No teams';
    $('statsEmpty').hidden = rows.length > 0;

    $('statsBody').innerHTML = rows.map((row) => {
      return '<tr>' +
        '<td><span class="game-main">' + esc(row.team || '—') + '</span></td>' +
        '<td class="number" data-sort-value="' + esc(row.games || '') + '">' + esc(row.games || '—') + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_off_epa_per_play || '') + '">' + metricCell(row.adj_off_epa_per_play, row.off_epa_play_rank) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_off_epa_per_pass || '') + '">' + metricCell(row.adj_off_epa_per_pass, row.off_epa_pass_rank) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_off_epa_per_rush || '') + '">' + metricCell(row.adj_off_epa_per_rush, row.off_epa_rush_rank) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_def_epa_per_play_allowed || '') + '">' + metricCell(row.adj_def_epa_per_play_allowed, row.def_epa_play_rank) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_def_epa_per_pass_allowed || '') + '">' + metricCell(row.adj_def_epa_per_pass_allowed, row.def_epa_pass_rank) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.adj_def_epa_per_rush_allowed || '') + '">' + metricCell(row.adj_def_epa_per_rush_allowed, row.def_epa_rush_rank) + '</td>' +
        '</tr>';
    }).join('');
  }

  function renderWeekSummary() {
    const upcoming = state.board.filter((row) => !isFinal(row));
    const completed = state.board.filter(isFinal);
    const spreadSignals = upcoming.filter((row) => isApprovedBet(row.spread_status)).length;
    const totalSignals = upcoming.filter((row) => isApprovedBet(row.total_status)).length;

    const maxAtsEdge = upcoming
      .filter((row) => isApprovedBet(row.spread_status))
      .reduce((best, row) => {
        const edge = num(row.spread_probability_edge);
        return edge === null ? best : Math.max(best, edge);
      }, 0);

    $('weekSummary').innerHTML =
      summaryCard('Games', String(upcoming.length), 'Upcoming this week') +
      summaryCard('Spread Bets', String(spreadSignals), 'Model-approved plays') +
      summaryCard('Total Bets', String(totalSignals), 'Model-approved plays') +
      summaryCard('Best Spread Edge', maxAtsEdge ? pct(maxAtsEdge, 1) : '—', 'Above sportsbook break-even');

    if (state.board.length) {
      $('weekLabel').textContent = state.board[0].season + ' · WEEK ' + Number(state.board[0].week);
    }
  }

  function filteredUpcoming() {
    const filter = $('weekFilter').value || 'all';
    let rows = state.board.filter((row) => !isFinal(row));

    if (filter === 'watch') {
      rows = rows.filter((row) => {
        return ['CAUTION', 'VALIDATED'].includes(String(row.spread_status).toUpperCase()) ||
          ['CAUTION', 'VALIDATED'].includes(String(row.total_status).toUpperCase());
      });
    } else if (filter === 'spread') {
      rows = rows.filter((row) => isApprovedBet(row.spread_status));
    } else if (filter === 'total') {
      rows = rows.filter((row) => isApprovedBet(row.total_status));
    }

    return rows.sort((a, b) => {
      const aBet = isApprovedBet(a.spread_status) || isApprovedBet(a.total_status);
      const bBet = isApprovedBet(b.spread_status) || isApprovedBet(b.total_status);
      if (aBet !== bBet) return aBet ? -1 : 1;

      const aEdge = num(a.spread_probability_edge) ?? -Infinity;
      const bEdge = num(b.spread_probability_edge) ?? -Infinity;
      if (aEdge !== bEdge) return bEdge - aEdge;

      return String(a.gameday).localeCompare(String(b.gameday));
    });
  }

  function renderUpcoming() {
    const rows = filteredUpcoming();

    $('upcomingEmpty').hidden = rows.length > 0;
    $('upcomingBody').innerHTML = rows.map((row) => {
      const recommended = isApprovedBet(row.spread_status) || isApprovedBet(row.total_status);
      return '<tr' + (recommended ? ' class="bet-row"' : '') + '>' +
        '<td data-sort-value="' + esc((row.gameday || '') + ' ' + row.away_team + ' ' + row.home_team) + '"><span class="game-main">' + esc(row.away_team + ' @ ' + row.home_team) + '</span><span class="game-sub">' + esc(dateLabel(row.gameday)) + '</span></td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_line || '') + '">' + esc(marketSpread(row)) + '</td>' +
        '<td class="number strong">' + esc(atsSideText(row)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_probability || '') + '">' + esc(pct(row.spread_probability, 1)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_probability_edge || '') + '">' + esc(pct(row.spread_probability_edge, 1)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_expected_value || '') + '">' + esc(pct(row.spread_expected_value, 1)) + '</td>' +
        '<td>' + statusText(row.spread_status) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.total_line || '') + '">' + esc(fmt(row.total_line, 1)) + '</td>' +
        '<td class="number strong">' + esc(totalBetText(row)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.total_probability_edge || '') + '">' + esc(betEdgeText(row.total_probability_edge, row.total_status)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.total_expected_value || '') + '">' + esc(betEvText(row.total_expected_value, row.total_status)) + '</td>' +
        '<td>' + statusText(row.total_status) + '</td>' +
        '</tr>';
    }).join('');
  }

  function spreadResult(row) {
    if (!isApprovedBet(row.spread_status)) return 'skip';
    const pick = String(row.spread_pick || '').toUpperCase();
    const line = num(row.spread_pick_line);
    const home = num(row.home_score);
    const away = num(row.away_score);

    if (!pick || line === null || home === null || away === null) return 'push';

    let pickedScore;
    let opponentScore;

    if (pick === String(row.home_team).toUpperCase()) {
      pickedScore = home;
      opponentScore = away;
    } else if (pick === String(row.away_team).toUpperCase()) {
      pickedScore = away;
      opponentScore = home;
    } else {
      return 'push';
    }

    const coveredBy = pickedScore + line - opponentScore;
    if (coveredBy > 0) return 'win';
    if (coveredBy < 0) return 'loss';
    return 'push';
  }

  function totalResult(row) {
    if (!isApprovedBet(row.total_status)) return 'skip';
    const pick = String(row.total_pick || '').toUpperCase();
    const line = num(row.total_line);
    const home = num(row.home_score);
    const away = num(row.away_score);

    if (!pick || line === null || home === null || away === null) return 'push';

    const total = home + away;
    if (total === line) return 'push';
    if (pick === 'OVER') return total > line ? 'win' : 'loss';
    if (pick === 'UNDER') return total < line ? 'win' : 'loss';
    return 'push';
  }

  function moneylineResult(row) {
    const pick = String(row.moneyline_pick || '').toUpperCase();
    const home = num(row.home_score);
    const away = num(row.away_score);

    if (!pick || home === null || away === null || home === away) return 'push';

    const winner = home > away ? String(row.home_team).toUpperCase() : String(row.away_team).toUpperCase();
    return pick === winner ? 'win' : 'loss';
  }

  function resultClass(result) {
    if (result === 'win') return ' result-win';
    if (result === 'loss') return ' result-loss';
    if (result === 'push') return ' result-push';
    return '';
  }

  function completedRowsHtml(rows) {
    return rows.map((row) => {
      const spreadGrade = spreadResult(row);
      const totalGrade = totalResult(row);
      const moneylineGrade = moneylineResult(row);

      return '<tr>' +
        '<td data-sort-value="' + esc((row.gameday || '') + ' ' + row.away_team + ' ' + row.home_team) + '"><span class="game-main">' + esc(row.away_team + ' @ ' + row.home_team) + '</span><span class="game-sub">' + esc(dateLabel(row.gameday)) + '</span></td>' +
        '<td class="number">' + esc(finalScore(row)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_line || '') + '">' + esc(marketSpread(row)) + '</td>' +
        '<td class="number' + resultClass(spreadGrade) + '">' + esc(atsSideText(row)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_probability || '') + '">' + esc(pct(row.spread_probability, 1)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.spread_probability_edge || '') + '">' + esc(pct(row.spread_probability_edge, 1)) + '</td>' +
        '<td>' + statusText(row.spread_status) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.total_line || '') + '">' + esc(fmt(row.total_line, 1)) + '</td>' +
        '<td class="number' + resultClass(totalGrade) + '">' + esc(totalBetText(row)) + '</td>' +
        '<td class="number" data-sort-value="' + esc(row.total_probability_edge || '') + '">' + esc(betEdgeText(row.total_probability_edge, row.total_status)) + '</td>' +
        '</tr>';
    }).join('');
  }

  function renderCompleted() {
    const rows = state.board
      .filter(isFinal)
      .sort((a, b) => String(b.gameday).localeCompare(String(a.gameday)));

    $('completedSection').hidden = rows.length === 0;
    $('completedBody').innerHTML = completedRowsHtml(rows);
  }

  function propMarkets() {
    const source = state.propEdges.length ? state.propEdges : state.props;
    return Array.from(new Set(source.map((row) => row.market).filter(Boolean))).sort();
  }

  function setupPropMarkets() {
    $('propMarket').innerHTML =
      '<option value="all">All markets</option>' +
      propMarkets().map((market) => '<option value="' + esc(market) + '">' + esc(titleCase(market)) + '</option>').join('');
  }

  function renderPropCallout() {
    if (state.propEdges.length) {
      $('propCallout').innerHTML =
        '<strong>Live prop lines loaded.</strong> The table compares the model with sportsbook lines and prices.';
    } else {
      const message = state.propForward.message || 'No sportsbook prop lines are currently archived.';
      $('propCallout').innerHTML =
        '<strong>Projection mode.</strong> ' + esc(message) + ' These rows are projections, not over/under recommendations.';
    }
  }

  function filteredProps() {
    const source = state.propEdges.length ? state.propEdges : state.props;
    const market = $('propMarket').value || 'all';
    const search = ($('propSearch').value || '').trim().toLowerCase();

    return source.filter((row) => {
      const marketMatch = market === 'all' || row.market === market;
      const searchMatch = !search || [row.player_name, row.team, row.opponent, row.position]
        .join(' ')
        .toLowerCase()
        .includes(search);

      return marketMatch && searchMatch;
    });
  }

  function renderProps() {
    const live = state.propEdges.length > 0;
    let rows = filteredProps();

    if (live) {
      rows.sort((a, b) => (num(b.model_ev_per_unit) || -999) - (num(a.model_ev_per_unit) || -999));

      $('propTitle').textContent = 'Prop Market Comparison';
      $('propSubtitle').textContent = 'Model projection compared with the current sportsbook quote.';
      $('propHead').innerHTML =
        '<tr><th>Player</th><th>Team / Opp</th><th>Market</th><th>Line</th><th>Projection</th><th>Edge</th><th>Lean</th><th>Model P</th><th>Price</th><th>Est. EV</th><th>Status</th></tr>';

      $('propBody').innerHTML = rows.slice(0, 250).map((row) => {
        const price = String(row.lean || '').toUpperCase() === 'OVER' ? row.price_over : row.price_under;

        return '<tr>' +
          '<td><span class="game-main">' + esc(row.player_name) + '</span><span class="game-sub">' + esc(row.position || '') + '</span></td>' +
          '<td>' + esc((row.team || '—') + (row.opponent ? ' vs ' + row.opponent : '')) + '</td>' +
          '<td>' + esc(titleCase(row.market)) + '</td>' +
          '<td class="number">' + esc(fmt(row.line, 1)) + '</td>' +
          '<td class="number strong">' + esc(fmt(row.projection, 1)) + '</td>' +
          '<td class="number">' + esc(signed(row.edge, 1)) + '</td>' +
          '<td class="number strong">' + esc(row.lean || '—') + '</td>' +
          '<td class="number">' + esc(pct(row.model_lean_probability, 1)) + '</td>' +
          '<td class="number">' + esc(odds(price)) + '</td>' +
          '<td class="number">' + esc(pct(row.model_ev_per_unit, 1)) + '</td>' +
          '<td>' + statusText(row.actionability || 'RESEARCH') + '</td>' +
          '</tr>';
      }).join('');
    } else {
      rows.sort((a, b) => String(a.market).localeCompare(String(b.market)) || String(a.player_name).localeCompare(String(b.player_name)));

      $('propTitle').textContent = 'Player Projections';
      $('propSubtitle').textContent = 'Model projections by player and market.';
      $('propHead').innerHTML =
        '<tr><th>Player</th><th>Team / Opp</th><th>Market</th><th>Projection</th><th>Recent Baseline</th><th>Difference</th><th>Games</th><th>Availability</th></tr>';

      $('propBody').innerHTML = rows.slice(0, 250).map((row) => {
        const projection = num(row.projection);
        const baseline = num(row.recent_baseline);
        const difference = projection !== null && baseline !== null ? projection - baseline : null;

        return '<tr>' +
          '<td><span class="game-main">' + esc(row.player_name) + '</span><span class="game-sub">' + esc(row.position || '') + '</span></td>' +
          '<td>' + esc((row.team || '—') + (row.opponent ? ' vs ' + row.opponent : '')) + '</td>' +
          '<td>' + esc(titleCase(row.market)) + '</td>' +
          '<td class="number strong">' + esc(fmt(row.projection, 1)) + '</td>' +
          '<td class="number">' + esc(fmt(row.recent_baseline, 1)) + '</td>' +
          '<td class="number">' + esc(signed(difference, 1)) + '</td>' +
          '<td class="number">' + esc(row.games_current_season || '—') + '</td>' +
          '<td>' + statusText(row.availability_flag || 'NOT LISTED') + '</td>' +
          '</tr>';
      }).join('');
    }

    const shown = Math.min(rows.length, 250);
    $('propCount').textContent = 'Showing ' + shown + ' of ' + rows.length + ' matching rows';
    $('propEmpty').hidden = rows.length > 0;
  }

  function recordText(summary) {
    if (!summary || !num(summary.decisions)) return '0-0';
    return String(summary.wins || 0) + '-' + String(summary.losses || 0) +
      ((summary.pushes || 0) ? '-' + String(summary.pushes) : '');
  }

  function propHistoryStats() {
    const settled = state.propHistory.filter((row) => ['WIN', 'LOSS'].includes(String(row.result).toUpperCase()));
    const wins = settled.filter((row) => String(row.result).toUpperCase() === 'WIN').length;
    const profit = settled.reduce((sum, row) => sum + (num(row.unit_profit) || 0), 0);

    return {
      decisions: settled.length,
      wins,
      losses: settled.length - wins,
      hitRate: settled.length ? wins / settled.length : null,
      roi: settled.length ? profit / settled.length : null
    };
  }

  function completedGradeStats(grader) {
    const grades = state.board.filter(isFinal).map(grader);
    const wins = grades.filter((grade) => grade === 'win').length;
    const losses = grades.filter((grade) => grade === 'loss').length;
    const pushes = grades.filter((grade) => grade === 'push').length;
    const decisions = wins + losses;

    return {
      wins,
      losses,
      pushes,
      decisions,
      hitRate: decisions ? wins / decisions : null
    };
  }

  function completedRecordText(stats) {
    if (!stats || (!stats.wins && !stats.losses && !stats.pushes)) return '0-0';
    return stats.wins + '-' + stats.losses + (stats.pushes ? '-' + stats.pushes : '');
  }

  function renderHistorySummary() {
    const spread = completedGradeStats(spreadResult);
    const total = completedGradeStats(totalResult);
    const props = propHistoryStats();
    const gameWins = spread.wins + total.wins;
    const gameLosses = spread.losses + total.losses;
    const gameDecisions = gameWins + gameLosses;
    const gameHitRate = gameDecisions ? gameWins / gameDecisions : null;

    $('historySummary').innerHTML =
      summaryCard('Spread Record', completedRecordText(spread), spread.decisions ? pct(spread.hitRate, 1) + ' win rate' : 'No settled spread bets') +
      summaryCard('Total Record', completedRecordText(total), total.decisions ? pct(total.hitRate, 1) + ' win rate' : 'No settled total bets') +
      summaryCard('All Game Bets', gameDecisions ? gameWins + '-' + gameLosses : '0-0', gameDecisions ? pct(gameHitRate, 1) + ' win rate' : 'No settled game bets') +
      summaryCard('Player Props', props.decisions ? props.wins + '-' + props.losses : '0-0', props.decisions ? pct(props.hitRate, 1) + ' win rate' : 'No settled player props');
  }

  function historyWeeks(rows) {
    const set = new Set();
    rows.forEach((row) => {
      if (row.season && row.week) set.add(row.season + '-' + row.week);
    });

    return Array.from(set).sort((a, b) => {
      const aa = a.split('-').map(Number);
      const bb = b.split('-').map(Number);
      return bb[0] - aa[0] || bb[1] - aa[1];
    });
  }

  function populateHistoryWeeks() {
    const rows = state.historyType === 'games'
      ? state.gameHistory.concat(state.board.filter(isFinal))
      : state.propHistory;

    $('historyWeek').innerHTML =
      '<option value="all">All weeks</option>' +
      historyWeeks(rows).map((key) => {
        const [season, week] = key.split('-');
        return '<option value="' + esc(key) + '">' + esc(season + ' Week ' + Number(week)) + '</option>';
      }).join('');
  }

  function filteredHistoryRows() {
    const rows = state.historyType === 'games' ? state.gameHistory : state.propHistory;
    const selected = $('historyWeek').value || 'all';

    if (selected === 'all') return rows.slice();
    return rows.filter((row) => row.season + '-' + row.week === selected);
  }

  function filteredCompletedHistoryRows() {
    const selected = $('historyWeek').value || 'all';
    let rows = state.board
      .filter(isFinal)
      .sort((a, b) => String(b.gameday).localeCompare(String(a.gameday)));

    if (selected !== 'all') {
      rows = rows.filter((row) => row.season + '-' + row.week === selected);
    }

    return rows;
  }

  function emptyHistory(title, text) {
    return '<div class="empty-state"><strong>' + esc(title) + '</strong><br>' + esc(text) + '</div>';
  }

  function gameHistoryTable(rows) {
    if (!rows.length) {
      return emptyHistory(
        'No forward game bets yet.',
        'A result only appears here if the prediction was locked before kickoff.'
      );
    }

    return '<div class="table-scroll"><table class="data-table">' +
      '<thead><tr><th>Week</th><th>Game</th><th>Final</th><th>Spread Bet</th><th>Spread Result</th><th>Total Bet</th><th>Total Result</th></tr></thead>' +
      '<tbody>' +
      rows.map((row) => {
        return '<tr>' +
          '<td class="number">' + esc(row.season + ' W' + Number(row.week)) + '</td>' +
          '<td><span class="game-main">' + esc(row.away_team + ' @ ' + row.home_team) + '</span><span class="game-sub">' + esc(dateLabel(row.gameday)) + '</span></td>' +
          '<td class="number">' + esc(row.final_score || '—') + '</td>' +
          '<td class="number">' + esc(spreadBetText(row)) + '</td>' +
          '<td>' + statusText(row.spread_result) + '</td>' +
          '<td class="number">' + esc(totalBetText(row)) + '</td>' +
          '<td>' + statusText(row.total_result) + '</td>' +
          '</tr>';
      }).join('') +
      '</tbody></table></div>';
  }

  function propHistoryTable(rows) {
    if (!rows.length) {
      return emptyHistory(
        'No settled player props yet.',
        'A result only appears here after a sportsbook line was archived before kickoff and later settled.'
      );
    }

    return '<div class="table-scroll"><table class="data-table">' +
      '<thead><tr><th>Week</th><th>Player</th><th>Market</th><th>Bet</th><th>Projection</th><th>Actual</th><th>Result</th><th>Units</th></tr></thead>' +
      '<tbody>' +
      rows.map((row) => {
        return '<tr>' +
          '<td class="number">' + esc(row.season + ' W' + Number(row.week)) + '</td>' +
          '<td><span class="game-main">' + esc(row.player_name) + '</span><span class="game-sub">' + esc((row.team || '') + (row.opponent ? ' vs ' + row.opponent : '')) + '</span></td>' +
          '<td>' + esc(titleCase(row.market)) + '</td>' +
          '<td class="number">' + esc((row.lean || '—') + ' ' + fmt(row.line, 1) + ' ' + odds(row.lean_price)) + '</td>' +
          '<td class="number">' + esc(fmt(row.projection, 1)) + '</td>' +
          '<td class="number">' + esc(fmt(row.actual, 1)) + '</td>' +
          '<td>' + statusText(row.result) + '</td>' +
          '<td class="number">' + esc(signed(row.unit_profit, 2)) + '</td>' +
          '</tr>';
      }).join('') +
      '</tbody></table></div>';
  }

  function completedHistoryTable(rows) {
    if (!rows.length) {
      return emptyHistory(
        'No completed model games for this week.',
        'Completed model results will appear here after games finish.'
      );
    }

    return '<div class="table-count"><strong>Completed Model Games</strong> · Green = correct, red = incorrect, gray = push.</div>' +
      '<div class="table-scroll"><table class="data-table">' +
      '<thead><tr><th>Week</th><th>Game</th><th>Final Score</th><th>Market Spread</th><th>Model Side</th><th>Cover %</th><th>Edge</th><th>Play</th><th>Market Total</th><th>Total Pick</th><th>Edge</th></tr></thead>' +
      '<tbody>' +
      rows.map((row) => {
        const spreadGrade = spreadResult(row);
        const totalGrade = totalResult(row);
        const moneylineGrade = moneylineResult(row);

        return '<tr>' +
          '<td class="number" data-sort-value="' + esc((Number(row.season) || 0) * 100 + (Number(row.week) || 0)) + '">' + esc(row.season + ' W' + Number(row.week)) + '</td>' +
          '<td data-sort-value="' + esc((row.gameday || '') + ' ' + row.away_team + ' ' + row.home_team) + '"><span class="game-main">' + esc(row.away_team + ' @ ' + row.home_team) + '</span><span class="game-sub">' + esc(dateLabel(row.gameday)) + '</span></td>' +
          '<td class="number">' + esc(finalScore(row)) + '</td>' +
          '<td class="number" data-sort-value="' + esc(row.spread_line || '') + '">' + esc(marketSpread(row)) + '</td>' +
          '<td class="number' + resultClass(spreadGrade) + '">' + esc(atsSideText(row)) + '</td>' +
          '<td class="number" data-sort-value="' + esc(row.spread_probability || '') + '">' + esc(pct(row.spread_probability, 1)) + '</td>' +
          '<td class="number" data-sort-value="' + esc(row.spread_probability_edge || '') + '">' + esc(pct(row.spread_probability_edge, 1)) + '</td>' +
          '<td>' + statusText(row.spread_status) + '</td>' +
          '<td class="number" data-sort-value="' + esc(row.total_line || '') + '">' + esc(fmt(row.total_line, 1)) + '</td>' +
          '<td class="number' + resultClass(totalGrade) + '">' + esc(totalBetText(row)) + '</td>' +
          '<td class="number" data-sort-value="' + esc(row.total_probability_edge || '') + '">' + esc(betEdgeText(row.total_probability_edge, row.total_status)) + '</td>' +
          '</tr>';
      }).join('') +
      '</tbody></table></div>';
  }

  function renderHistory() {
    const rows = filteredHistoryRows();

    if (state.historyType === 'games') {
      const completedRows = filteredCompletedHistoryRows();
      let html = completedHistoryTable(completedRows);

      if (rows.length) {
        html += '<div class="table-count" style="margin-top:20px"><strong>Audited Forward Bet Record</strong> · Only pre-kickoff locked predictions.</div>' +
          gameHistoryTable(rows);
      } else {
        html += '<div class="table-count" style="margin-top:14px">Audited forward record: no pre-kickoff locked settled bets yet.</div>';
      }

      $('historyContent').innerHTML = html;
    } else {
      $('historyContent').innerHTML = propHistoryTable(rows);
    }
  }

  function renderModelSummary() {
    const independent = state.modelReport.independent_model || {};

    $('modelSummary').innerHTML =
      summaryCard('Test Season', String(state.modelReport.holdout_season || '—'), 'Held out from model training') +
      summaryCard('Winner Accuracy', pct(independent.winner_accuracy, 1), 'Straight-up winner') +
      summaryCard('Avg Margin Error', fmt(independent.margin_mae, 2), 'Points per game') +
      summaryCard('Avg Total Error', fmt(independent.total_mae, 2), 'Points per game');
  }

  function validationTable(data) {
    const thresholds = (data && data.thresholds) || {};
    const keys = Object.keys(thresholds).sort((a, b) => Number(a) - Number(b));

    return '<table class="data-table">' +
      '<thead><tr><th>Minimum Edge</th><th>Bets</th><th>Record</th><th>Win Rate</th><th>ROI @ -110</th><th>Backtest</th></tr></thead>' +
      '<tbody>' +
      (keys.length ? keys.map((key) => {
        const row = thresholds[key] || {};
        const label = row.stable
          ? '<span class="status-text bet">PASSED</span>'
          : '<span class="status-text pass">NOT PROVEN</span>';
        return '<tr>' +
          '<td class="number">' + esc((Number(key) * 100).toFixed(1) + '%+') + '</td>' +
          '<td class="number">' + esc(row.bets || 0) + '</td>' +
          '<td class="number">' + esc((row.wins || 0) + '-' + (row.losses || 0)) + '</td>' +
          '<td class="number">' + esc(pct(row.win_rate, 1)) + '</td>' +
          '<td class="number">' + esc(pct(row.roi_at_minus_110, 1)) + '</td>' +
          '<td>' + label + '</td>' +
          '</tr>';
      }).join('') : '<tr><td colspan="6">No historical test data available.</td></tr>') +
      '</tbody></table>';
  }

  function renderModelValidation() {
    const walkForward = state.modelReport.walk_forward_market_validation || {};
    $('spreadValidation').innerHTML = validationTable(walkForward.spread || {});
    $('totalValidation').innerHTML = validationTable(walkForward.total || {});

    const markets = state.propReport.markets || {};
    const keys = Object.keys(markets).sort();

    $('playerValidationBody').innerHTML = keys.length ? keys.map((key) => {
      const row = markets[key] || {};
      const modelMae = num(row.blended_mae != null ? row.blended_mae : row.model_mae);
      const baselineMae = num(row.baseline_mae);
      const difference = modelMae !== null && baselineMae !== null ? modelMae - baselineMae : null;

      return '<tr>' +
        '<td>' + esc(titleCase(key)) + '</td>' +
        '<td class="number">' + esc(fmt(modelMae, 2)) + '</td>' +
        '<td class="number">' + esc(fmt(baselineMae, 2)) + '</td>' +
        '<td class="number">' + esc(signed(difference, 2)) + '</td>' +
        '<td class="number">' + esc(row.oof_rows || 0) + '</td>' +
        '</tr>';
    }).join('') : '<tr><td colspan="5">No player validation report available.</td></tr>';
  }


  function dateET() {
    const parts = new Intl.DateTimeFormat('en-US', {timeZone:'America/New_York', year:'numeric', month:'2-digit', day:'2-digit'}).formatToParts(new Date());
    const part = k => parts.find(p => p.type === k).value;
    return part('year')+'-'+part('month')+'-'+part('day');
  }

  function dashboardLeaders(id, rows, label, metric, formatter) {
    $(id).innerHTML = rows.length ? rows.slice(0,5).map((r,i) =>
      '<div class="dashboard-leader"><span class="dashboard-rank">' + (i+1) + '</span><div>' + esc(label(r)) +
      '</div><strong>' + esc(formatter(r[metric])) + '</strong></div>'
    ).join('') : '<p class="dashboard-muted">No published data available.</p>';
  }

  function renderDashboard() {
    const board=state.board, teams=state.teamStats, fantasy=state.fantasy;
    const snapshots=Array.from(new Set(board.map(r=>String(r.season)+' · Week '+String(r.week))));
    $('dashWeek').textContent=snapshots.length===1?snapshots[0]:snapshots.length?'Mixed-week snapshot':'Unavailable';
    const timestamps=board.map(r=>r.snapshot_at_utc).filter(Boolean).sort();
    const last=timestamps[timestamps.length-1];
    $('dashBoardDate').textContent=last?'Board snapshot: '+last:'No board timestamp published.';
    const dates=board.map(r=>r.gameday).filter(Boolean).sort();
    const maxDate=dates[dates.length-1];
    const today=dateET();

    const boardWarning = !board.length ? 'No published game board available.' : maxDate && maxDate < today ? 'Archived game-board snapshot: the listed game dates have passed. These projections are not current upcoming fixtures; scores may not have been graded.' : '';
    $('boardFreshness').textContent=boardWarning;
    $('boardFreshness').hidden=!boardWarning;
    $('boardFreshness').classList.toggle('is-warning',Boolean(boardWarning));
    const messages=[];
    if (!board.length) messages.push('Game board unavailable.');
    else if (maxDate && maxDate < today) messages.push('Game board dates have passed; do not treat this as the current week.');

    if (!teams.length) messages.push('Team ratings unavailable.');
    if (!fantasy.length) messages.push('Historical fantasy leaderboard unavailable.');

    $('dashHealth').textContent=messages.length?messages.join(' '):'Published data snapshots loaded. Dates and model limitations are shown on each page.';
    $('dashHealth').classList.toggle('is-warning',messages.length>0);
    const model=state.modelReport.independent_model||{};
    $('dashSummary').innerHTML=summaryCard('Published games',board.length?board.length:'—','Board rows, not live fixtures')+
      summaryCard('Team ratings',teams.length?new Set(teams.map(r=>r.team)).size:'—','Published team dataset')+
      summaryCard('Margin error',fmt(model.margin_mae,2),'Holdout points per game')+
      summaryCard('Winner accuracy',pct(model.winner_accuracy,1),'Holdout '+(state.modelReport.holdout_season||'unavailable'));
    const rank=(k,dir)=>teams.filter(r=>num(r[k])!==null).slice().sort((a,b)=>dir*(num(a[k])-num(b[k])));
    dashboardLeaders('dashOffense',rank('adj_off_epa_per_play',-1),r=>r.team,'adj_off_epa_per_play',v=>signed(v,3));
    dashboardLeaders('dashDefense',rank('adj_def_epa_per_play_allowed',1),r=>r.team,'adj_def_epa_per_play_allowed',v=>signed(v,3));
    renderDashboardGames();
  }


  function teamForecastValid() {
    const v=state.teamForecast;
    return Boolean(v && v.schema_version===1 && Number.isInteger(v.season) && Number.isInteger(v.week) &&
      Array.isArray(v.games) && v.games.length && v.games.every(g=>g.home_team && g.away_team && g.game_id && g.gameday && num(g.model_home_score)!==null && num(g.model_away_score)!==null));
  }


  const TEAM_BRANDS = {ARI:['Cardinals','ari'],ATL:['Falcons','atl'],BAL:['Ravens','bal'],BUF:['Bills','buf'],CAR:['Panthers','car'],CHI:['Bears','chi'],CIN:['Bengals','cin'],CLE:['Browns','cle'],DAL:['Cowboys','dal'],DEN:['Broncos','den'],DET:['Lions','det'],GB:['Packers','gb'],HOU:['Texans','hou'],IND:['Colts','ind'],JAX:['Jaguars','jax'],KC:['Chiefs','kc'],LA:['Rams','lar'],LAR:['Rams','lar'],LAC:['Chargers','lac'],LV:['Raiders','lv'],MIA:['Dolphins','mia'],MIN:['Vikings','min'],NE:['Patriots','ne'],NO:['Saints','no'],NYG:['Giants','nyg'],NYJ:['Jets','nyj'],PHI:['Eagles','phi'],PIT:['Steelers','pit'],SEA:['Seahawks','sea'],SF:['49ers','sf'],TB:['Buccaneers','tb'],TEN:['Titans','ten'],WAS:['Commanders','wsh']};
  function teamLogo(team){
    const brand=TEAM_BRANDS[team];
    return brand?'<span class="team-logo"><img class="sports-image" loading="lazy" width="44" height="44" alt="" src="https://a.espncdn.com/i/teamlogos/nfl/500/'+brand[1]+'.png"><span class="image-fallback" hidden>'+esc(team)+'</span></span>':'<span class="team-logo">'+esc(team)+'</span>';
  }
  function safePortrait(value){
    try {const u=new URL(value);return u.protocol==='https:'&&['a.espncdn.com','cdn.espn.com','static.www.nfl.com','static.nfl.com','www.nfl.com','resources.nfl.com'].includes(u.hostname)?u.href:'';} catch(e){return '';}
  }
  function portraitFor(team,row){
    const p=state.portraits;
    if(!p||p.schema_version!==1||Number(p.season)!==Number(row.season)||Number(p.week)!==Number(row.week))return null;
    const q=p.teams?.[team];
    return Array.isArray(q)&&q.length&&q[0].name?q[0]:null;
  }
  function headshot(q){
    const url=q&&safePortrait(q.headshot_url);
    return url?'<span class="qb-portrait"><img class="sports-image" loading="lazy" width="64" height="48" src="'+esc(url)+'" alt="'+esc(q.name)+'"><span class="image-fallback" hidden>QB</span></span>':'';
  }
  function teamIdentity(team,row,scenario){
    const q=portraitFor(team,row);
    // Do not assign a headshot to a differently named conditional QB.
    const matched=q&&(!scenario||scenario.name===q.name)?q:null;
    const name=scenario?.name||matched?.name;
    return '<div class="game-team-identity">'+teamLogo(team)+'<div class="game-team-name"><strong>'+esc(TEAM_BRANDS[team]?.[0]||team)+'</strong><small>'+esc(team)+(name?' · '+esc(name)+' (QB candidate)':'')+'</small></div>'+headshot(matched)+'</div>';
  }

  function renderDashboardGames() {
    const v=state.teamForecast;
    const fresh=teamForecastValid();
    const board=fresh?v.games:state.board;
    const rows=board.slice().sort((a,b)=>String(a.gameday+' '+(a.gametime||'')).localeCompare(String(b.gameday+' '+(b.gametime||''))));
    if(fresh){
      $('dashWeek').textContent=v.season+' · Week '+v.week;
      $('dashBoardDate').textContent='Team forecast · '+v.generated_at_utc+' · '+v.method;
      $('dashHealth').textContent=rows.every(r=>r.gameday<dateET())?'Archived team forecast. Game dates have passed.': 'Team-model projections; injuries, quarterback availability and weather not incorporated. '+(state.teamStats.length?'Team comparison uses separately published ratings.':'Team comparison ratings unavailable.');
      $('dashHealth').classList.toggle('is-warning',rows.every(r=>r.gameday<dateET()));
    } else if(!state.teamForecastLoading) {
      $('dashHealth').textContent+=' Dedicated team forecast unavailable; showing the labeled legacy snapshot.';
    }
    if(fresh){const card=$('dashSummary').querySelector('.summary-card');if(card)card.outerHTML=summaryCard('Forecast games',rows.length,'Independent team projections');}
    $('dashGameCards').innerHTML=rows.length?rows.map(row=>{
      const margin=num(row.model_home_margin),total=num(row.model_total);
      const hs=num(row.model_home_score)??(margin===null||total===null?null:(total+margin)/2);
      const as=num(row.model_away_score)??(margin===null||total===null?null:(total-margin)/2);
      const past=row.gameday<dateET();
      const winner=hs===null||as===null?'Unavailable':hs===as?'Even':(hs>as?row.home_team:row.away_team)+' by '+Math.abs(hs-as).toFixed(1);
      const matchup=(a,d,key)=>{const x=num(a?.['adj_off_epa_per_'+key]),y=num(d?.['adj_def_epa_per_'+key+'_allowed']);return x===null||y===null?'—':signed(x,3)+' / '+signed(y,3);};
      const away=state.teamStats.find(t=>t.team===row.away_team),home=state.teamStats.find(t=>t.team===row.home_team);
      return '<article class="game-card"><div class="game-card-top"><span>'+esc(dateLabel(row.gameday)+' '+(row.gametime||''))+'</span><span>'+esc(isFinal(row)?'Final':past?'Archived projection':fresh?'Team forecast':'Legacy projection')+'</span></div>'+
        '<div class="game-card-team">'+teamIdentity(row.away_team,row)+'<b>'+esc(isFinal(row)?row.away_score:fmt(as,1))+'</b></div>'+
        '<div class="game-card-team">'+teamIdentity(row.home_team,row)+'<b>'+esc(isFinal(row)?row.home_score:fmt(hs,1))+'</b></div>'+
        '<div class="game-card-market"><div><small>Projected margin</small><strong>'+esc(winner)+'</strong></div><div><small>Projected total</small><strong>'+esc(fmt(hs===null||as===null?null:hs+as,1))+'</strong></div></div>'+
        '<div class="dashboard-matchup-rates"><small>Published adjusted EPA · offense / opposing defense allowed</small>'+
        '<div><span>'+esc(row.away_team)+' pass</span><b>'+esc(matchup(away,home,'pass'))+'</b></div><div><span>'+esc(row.home_team)+' pass</span><b>'+esc(matchup(home,away,'pass'))+'</b></div>'+
        '<div><span>'+esc(row.away_team)+' rush</span><b>'+esc(matchup(away,home,'rush'))+'</b></div><div><span>'+esc(row.home_team)+' rush</span><b>'+esc(matchup(home,away,'rush'))+'</b></div></div>'+
        '<button type="button" class="dashboard-compare" data-compare-away="'+esc(row.away_team)+'" data-compare-home="'+esc(row.home_team)+'">Full matchup breakdown →</button></article>';
    }).join(''):'<p class="notice">No game predictions available. No estimates substituted.</p>';
  }

  async function loadTeamForecast() {
    state.teamForecast=await fetchJson('outputs/team_game_forecasts.json');
    state.teamForecastLoading=false;renderDashboard();
  }

  function setRoute(route) {
    const valid = ['dashboard', 'week', 'stats', 'matchup', 'fantasy', 'props', 'history', 'model'];
    if (!valid.includes(route)) route = 'dashboard';

    document.querySelectorAll('.page').forEach((page) => {
      page.classList.toggle('is-active', page.id === 'page-' + route);
    });

    document.querySelectorAll('[data-route]').forEach((button) => {
      const active = button.getAttribute('data-route') === route;
      button.classList.toggle('is-active', active);
      if (button.closest('.site-nav')) { if (active) button.setAttribute('aria-current', 'page'); else button.removeAttribute('aria-current'); }
    });

    if (window.location.hash !== '#' + route) {
      history.replaceState(null, '', '#' + route);
    }

    window.scrollTo(0, 0);
  }

  function sortableValue(cell) {
    const raw = cell && cell.dataset && cell.dataset.sortValue !== undefined
      ? cell.dataset.sortValue
      : (cell ? cell.textContent.trim() : '');

    if (!raw || raw === '—') {
      return { empty: true, numeric: false, value: '' };
    }

    const normalized = String(raw).replace(/[%,$]/g, '').trim();
    if (/^[+-]?\d+(?:\.\d+)?$/.test(normalized)) {
      return { empty: false, numeric: true, value: Number(normalized) };
    }

    return { empty: false, numeric: false, value: String(raw).toLowerCase() };
  }

  function sortTableFromHeader(header) {
    const table = header.closest('table');
    if (!table || !table.tBodies.length) return;

    const headers = Array.from(header.parentElement.children);
    const column = headers.indexOf(header);
    if (column < 0) return;

    const tbody = table.tBodies[0];
    const rows = Array.from(tbody.rows);
    if (rows.length < 2) return;

    const sample = rows
      .map((row) => sortableValue(row.cells[column]))
      .find((value) => !value.empty);
    const numeric = Boolean(sample && sample.numeric);

    const sameColumn = Number(table.dataset.sortColumn) === column;
    const previous = table.dataset.sortDirection || '';
    const preferredDirection = header.dataset.sortDefault;
    const direction = sameColumn
      ? (previous === 'desc' ? 'asc' : 'desc')
      : (preferredDirection || (numeric ? 'desc' : 'asc'));

    rows.sort((a, b) => {
      const left = sortableValue(a.cells[column]);
      const right = sortableValue(b.cells[column]);

      if (left.empty && right.empty) return 0;
      if (left.empty) return 1;
      if (right.empty) return -1;

      let comparison;
      if (left.numeric && right.numeric) {
        comparison = left.value - right.value;
      } else {
        comparison = String(left.value).localeCompare(String(right.value));
      }

      return direction === 'asc' ? comparison : -comparison;
    });

    rows.forEach((row) => tbody.appendChild(row));

    table.dataset.sortColumn = String(column);
    table.dataset.sortDirection = direction;

    headers.forEach((item) => item.removeAttribute('aria-sort'));
    header.setAttribute(
      'aria-sort',
      direction === 'asc' ? 'ascending' : 'descending'
    );
  }

  function bindEvents() {
    document.addEventListener('error',event=>{const img=event.target;if(img instanceof HTMLImageElement&&img.classList.contains('sports-image')){img.hidden=true;const fallback=img.nextElementSibling;if(fallback)fallback.hidden=false;}},true);
    document.addEventListener('click', (event) => {
      const compare = event.target.closest('[data-compare-away]');
      if(compare){const a=$('matchupTeamA'),b=$('matchupTeamB'); const away=compare.dataset.compareAway,home=compare.dataset.compareHome; if(Array.from(a.options).some(o=>o.value===away)&&Array.from(b.options).some(o=>o.value===home)){a.value=away;b.value=home;a.dispatchEvent(new Event('change'));} setRoute('matchup');return;}
      const header = event.target.closest('.data-table th');
      if (header) sortTableFromHeader(header);
    });

    document.querySelectorAll('[data-route]').forEach((element) => {
      element.addEventListener('click', (event) => {
        event.preventDefault();
        setRoute(element.getAttribute('data-route'));
      });
    });

    $('weekFilter').addEventListener('change', renderUpcoming);
    $('statsSearch').addEventListener('input', renderStats);
    $('fantasyPosition').addEventListener('change', renderFantasy);
    $('fantasySearch').addEventListener('input', renderFantasy);
    $('propMarket').addEventListener('change', renderProps);
    $('propSearch').addEventListener('input', renderProps);
    $('historyWeek').addEventListener('change', renderHistory);

    document.querySelectorAll('[data-history]').forEach((button) => {
      button.addEventListener('click', () => {
        state.historyType = button.getAttribute('data-history');

        document.querySelectorAll('[data-history]').forEach((item) => {
          item.classList.toggle('is-active', item === button);
        });

        populateHistoryWeeks();
        renderHistory();
      });
    });
  }

  function renderGameCards(qbReport) {
    const host = $('gameCards');
    if (!host) return;
    const qbs = new Map((qbReport.games || []).map(g => [g.game_id, g]));
    const sameWeek = state.board.length && Number(qbReport.week) === Number(state.board[0].week) && Number(qbReport.season) === Number(state.board[0].season);
    const rows = state.board.slice().sort((a,b) => String(a.gameday+' '+(a.gametime||'')).localeCompare(String(b.gameday+' '+(b.gametime||''))));
    if (!rows.length) { host.textContent = 'No games in the current published snapshot.'; return; }
    host.innerHTML = rows.map(row => {
      const q = sameWeek ? qbs.get(row.game_id) : null;
      const final = isFinal(row);
      const margin = num(row.model_home_margin), total = num(row.model_total);
      const homeScore = margin === null || total === null ? '—' : fmt((total+margin)/2,1);
      const awayScore = margin === null || total === null ? '—' : fmt((total-margin)/2,1);
      const primary = q && q.scenarios && q.scenarios[0];
      const label = final ? 'Final score' : row.gameday && row.gameday < dateET() ? 'Archived projection · not graded' : primary ? 'QB-conditional projection' : 'Team-only projection · QB unverified';
      const qbLabel = side => {
        const choices = q && q[side] || [];
        if (!choices.length) return 'QB unverified';
        return choices[0].name + ' · ' + (choices[0].status === 'UNKNOWN' ? 'availability unconfirmed' : choices[0].status.toLowerCase());
      };
      const scenarios = q && q.scenarios || [];
      return '<article class="game-card"><div class="game-card-top"><span>'+esc(dateLabel(row.gameday))+' '+esc(row.gametime||'')+'</span><span>'+esc(label)+'</span></div>'+
        '<div class="game-card-team">'+teamIdentity(row.away_team,row,q?.away?.[0])+'<b>'+esc(final?row.away_score:primary?fmt(primary.away_score,1):awayScore)+'</b></div>'+
        '<div class="game-card-team">'+teamIdentity(row.home_team,row,q?.home?.[0])+'<b>'+esc(final?row.home_score:primary?fmt(primary.home_score,1):homeScore)+'</b></div>'+
        '<div class="game-card-market"><div><small>Market spread</small><strong>'+esc(marketSpread(row))+'</strong></div><div><small>Market total</small><strong>'+esc(fmt(row.total_line,1))+'</strong></div><div><small>Model total</small><strong>'+esc(fmt(primary?primary.total:total,1))+'</strong></div></div>'+
        '<details class="game-card-details"><summary>Matchup details</summary><p>Team-model margin: '+esc(signed(margin,1))+' (home). QB scenarios are conditional research projections, not confirmed starters or validated betting picks.</p>'+
        (primary ? '<div class="qb-scenarios">'+scenarios.map(x=>'<div><small>'+esc(x.away_qb)+' vs '+esc(x.home_qb)+'</small><strong>'+esc(row.away_team)+' '+esc(fmt(x.away_score,1))+' – '+esc(fmt(x.home_score,1))+' '+esc(row.home_team)+'</strong><small>Total '+esc(fmt(x.total,1))+'</small></div>').join('')+'</div>' : '<p>No verified depth-chart QB scenario is available for this game.</p>')+
        '</details></article>';
    }).join('');
  }

  async function load() {
    const [
      board,
      teamStats,
      teamState,
      fantasy,
      props,
      propEdges,
      gameHistory,
      propHistory,
      historySummary,
      modelReport,
      propReport,
      propForward
    ] = await Promise.all([
      fetchCsv(PATHS.board),
      fetchCsv(PATHS.teamStats),
      fetchCsv(PATHS.teamState),
      fetchCsv(PATHS.fantasy),
      fetchCsv(PATHS.props),
      fetchCsv(PATHS.propEdges),
      fetchCsv(PATHS.gameHistory),
      fetchCsv(PATHS.propHistory),
      fetchJson(PATHS.historySummary),
      fetchJson(PATHS.modelReport),
      fetchJson(PATHS.propReport),
      fetchJson(PATHS.propForward)
    ]);

    state.board = board;
    state.teamStats = teamStats;
    state.teamState = teamState;
    state.fantasy = fantasy;
    state.props = props;
    state.propEdges = propEdges;
    state.gameHistory = gameHistory;
    state.propHistory = propHistory;
    state.historySummary = historySummary;
    state.modelReport = modelReport;
    state.propReport = propReport;
    state.propForward = propForward;

    renderDashboard();
    renderWeekSummary();
    renderGameCards({});
    fetchJson('outputs/qb_matchups.json').then(report=>{state.qbReport=report;renderGameCards(report);}).catch(() => {});
    renderUpcoming();
    renderCompleted();
    renderStats();
    if (window.NFLMatchup) window.NFLMatchup.init(state.teamStats, state.teamState, state.board, state.modelReport);
    renderFantasy();
    if (!state.fantasy.length) loadFantasyFallback();

    setupPropMarkets();
    renderPropCallout();
    renderProps();

    renderHistorySummary();
    populateHistoryWeeks();
    renderHistory();

    renderModelSummary();
    renderModelValidation();

    const generatedAt = state.propReport.generated_at_utc || state.modelReport.generated_at_utc || '';
    $('refreshStamp').textContent = generatedAt
      ? 'Data refresh: ' + String(generatedAt).replace('T', ' ').replace('+00:00', ' UTC').replace('Z', ' UTC')
      : '';

    const ready = board.length && teamStats.length;
    $('loadState').classList.toggle('ok', Boolean(ready));
    $('loadState').classList.toggle('error', !ready);
    $('loadState').textContent = ready ? 'Snapshots loaded' : 'Partial data';

  }

  bindEvents();
  setRoute((window.location.hash || '#dashboard').slice(1));
  window.addEventListener('hashchange', () => setRoute((window.location.hash || '#dashboard').slice(1)));

  fetchJson('outputs/qb_portraits.json').then(p=>{state.portraits=p||{};renderDashboardGames();renderGameCards(state.qbReport);}).catch(()=>{});
  loadTeamForecast().catch(error=>{ console.error(error); state.teamForecastLoading=false; state.teamForecast={}; renderDashboard(); });
  load().catch((error) => {
    console.error(error);
    $('loadState').classList.add('error');
    $('loadState').textContent = 'Data error';
  });
})();
