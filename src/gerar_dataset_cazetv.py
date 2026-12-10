# Gerador de DATASET SINTÉTICO (1 linha por minuto de live) - CazéTV / LiveMode (futebol).
# Alvos de ML previstos: espectadores_t_mais_5m, pico_final_live, delta_likes_1m, delta_inscritos_1m.

# Uso:
#     pip install pandas numpy pyarrow
#     python gerar_dataset_cazetv.py --seed 42 --saida saida_cazetv

# Saídas (pasta --saida):
#     dataset_lives_minuto.csv / .parquet  -> 1 linha por minuto de live
#     lives_resumo.csv                     -> 1 linha por live (usado no split por live_id)

# Convenções:
#     - Horários em BRT (America/Sao_Paulo). minuto_live começa em 0.
#     - dia_semana: 0=segunda ... 6=domingo. hora_inicio: hora cheia (0-23) do início da live.
#     - Sentinela CAP_MIN (120) em "minutos_desde_*" = nunca ocorreu ou faz >= 120 min.
#     - Só `jogo_ao_vivo` tem placar/eventos; nos demais tipos esses campos ficam em 0/'nenhum'.
#     - espectadores_t_mais_5m é NaN nos 5 últimos minutos de cada live (sem futuro disponível).


from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. CONFIGURAÇÃO
# ----------------------------------------------------------------------------
DATA_INICIO = date(2026, 11, 9)           # janela: 30 dias a partir desta data
N_DIAS = 30
CAP_MIN = 120                              # sentinela para "minutos_desde_*"
FERIADOS = {date(2026, 11, 15), date(2026, 11, 20)}  # Proclamação da República, Consciência Negra

# Campeonatos: fator de audiência (público BR), prob. de jogo por dia da semana (seg..dom),
# faixas de horário (BRT) para dia útil e fim de semana.
LIGAS = {
    "brasileirao": dict(fator=1.00, p=[.20, .45, .55, .45, .30, .80, .85],
                        slots_sem=[(19, 30), (20, 0), (21, 30)],
                        slots_fds=[(16, 0), (18, 30), (20, 30), (21, 0)]),
    "premier_league": dict(fator=0.80, p=[.30, .45, .45, .25, .30, .75, .70],
                           slots_sem=[(16, 45), (17, 0)],
                           slots_fds=[(9, 30), (11, 0), (12, 0), (13, 30), (14, 30)]),
    "la_liga": dict(fator=0.75, p=[.30, .35, .35, .30, .35, .65, .70],
                    slots_sem=[(15, 0), (17, 0)],
                    slots_fds=[(10, 0), (12, 15), (14, 30), (17, 0)]),
    "serie_a": dict(fator=0.55, p=[.25, .30, .30, .25, .30, .60, .65],
                    slots_sem=[(14, 30), (16, 45)],
                    slots_fds=[(8, 30), (11, 0), (14, 0), (16, 45)]),
    "ligue_1": dict(fator=0.40, p=[.15, .25, .25, .20, .30, .55, .55],
                    slots_sem=[(16, 45), (17, 0)],
                    slots_fds=[(11, 0), (13, 0), (15, 0), (17, 0)]),
}

# Programas: base de audiência (hierarquia: roda_de_bobo > geral > quadra > seis_em_um > outros),
# nº de episódios no mês, dias da semana permitidos (0=seg) e horas de início típicas.
PROGRAMAS = {
    "roda_de_bobo":     dict(base=45_000, n=20, dias=[0, 1, 2, 3, 4], horas=[17, 18, 19]),
    "geral_cazetv":     dict(base=30_000, n=16, dias=[0, 1, 2, 3, 4], horas=[11, 12, 13]),
    "quadra_aberta":    dict(base=20_000, n=12, dias=[1, 3, 5],       horas=[19, 20, 21]),
    "seis_em_um":       dict(base=13_000, n=12, dias=[0, 1, 2, 3, 4], horas=[15, 16, 17]),
    "outros_programas": dict(base=8_000,  n=36, dias=list(range(7)),  horas=list(range(9, 23))),
}
N_REPRISES = 55                             # cada reprise reexibe um jogo já ocorrido (dia seguinte)

MULT_DIA_JOGO = [.85, .88, .95, .92, .95, 1.10, 1.18]
MULT_DIA_PROG = [1.00, 1.00, 1.02, 1.00, .95, .85, .90]
MULT_CONC = np.array([1.0, 0.90, 0.78])     # concorrencia_nivel 0/1/2
RATE_LIKE = {"jogo_ao_vivo": .0011, "reprise": .0007}   # likes/espectador/min (default programas: .0018)
RATE_SUB = {"jogo_ao_vivo": .00010, "reprise": .00006}  # inscritos/espectador/min (default: .00016)

COLUNAS = [
    "live_id", "data_live", "minuto_live", "dia_semana", "hora_inicio", "feriado",
    "tipo_live", "esporte", "campeonato", "relevancia_confronto", "fase_mata_mata",
    "diferenca_forca_times", "estudio_flag",
    "espectadores_atuais", "delta_1m", "media_movel_5m", "media_movel_10m", "engajamento_minuto",
    "likes_acumulados", "delta_likes_1m", "inscritos_acumulados", "delta_inscritos_1m",
    "gatilho_5m", "contador_tela_flag", "minutos_desde_gatilho_ou_contador",
    "placar_diferenca", "qtd_gols_ate_o_momento", "evento_critico_tipo", "minutos_desde_evento_critico",
    "concorrencia_nivel", "tracao_social_previa",
    "espectadores_t_mais_5m", "pico_final_live",
]


# ----------------------------------------------------------------------------
# 2. AGENDA (estágio 1: define TODAS as lives antes de simular minuto a minuto)
# ----------------------------------------------------------------------------
@dataclass
class LiveSpec:
    tipo: str
    start_abs: int            # minutos desde 00:00 do dia 0 da janela
    dur: int                  # duração total (min)
    campeonato: str
    rel: float                # relevância do confronto (jogo/reprise) ou da pauta (programas)
    forca_diff: float         # (força mandante - visitante)/100, com sinal
    mata_mata: int
    estudio: int
    tracao: float             # tração social prévia [0,1]
    base: float               # nível base de audiência (antes dos multiplicadores)
    pre: int = 0              # minutos de pré-jogo (só jogo)
    a1: int = 0               # acréscimos 1º tempo
    a2: int = 0               # acréscimos 2º tempo
    origem: Optional["LiveSpec"] = None   # jogo de origem (só reprise)
    live_id: str = ""
    grupo: str = ""           # grupo de split (reprise herda o live_id do jogo de origem)

    @property
    def match_len(self) -> int:
        return 45 + self.a1 + 15 + 45 + self.a2

    @property
    def kickoff(self) -> int:  # minuto absoluto do apito inicial
        return self.start_abs + self.pre


def gerar_jogos(rng: np.random.Generator) -> list[LiveSpec]:
    """Até 1 jogo/dia/campeonato; horários coerentes com cada liga."""
    jogos = []
    for camp, cfg in LIGAS.items():
        for d in range(N_DIAS):
            dia = DATA_INICIO + timedelta(days=d)
            wd = dia.weekday()
            if rng.random() >= cfg["p"][wd]:
                continue
            slots = cfg["slots_fds"] if wd >= 5 else cfg["slots_sem"]
            hh, mm = slots[rng.integers(len(slots))]

            # força dos times, relevância, mata-mata
            fh, fa = np.clip(rng.normal(70, 12, 2), 40, 95)
            diff = (fh - fa) / 100
            rival = rng.random() < 0.15
            mata = int(rng.random() < 0.05)  # copa/decisão eliminatória (raro em pontos corridos)
            rel = (0.45 * ((fh + fa) / 2 - 40) / 55 + 0.25 * (1 - min(abs(diff) * 1.5, 1))
                   + 0.20 * rival + 0.10 * rng.random())
            rel = float(np.clip(rel + 0.12 * mata, 0, 1))
            tracao = float(np.clip(0.55 * rel + 0.45 * rng.beta(2, 3), 0, 1))
            base = 150_000 * cfg["fator"] * (0.35 + 1.3 * rel ** 1.3) * rng.lognormal(0, 0.20)

            # estrutura da live: pré + jogo (45+a1 | 15 | 45+a2) + pós; D ~ N(300,35) em [180,360]
            D = int(np.clip(rng.normal(300, 35), 180, 360))
            a1, a2 = int(rng.integers(1, 5)), int(rng.integers(3, 9))
            match_len = 45 + a1 + 15 + 45 + a2
            pre_max = D - match_len - 20                      # garante >= 20 min de pós-jogo
            pre = int(np.clip(rng.normal(80, 20), 30, pre_max))
            kick = d * 1440 + hh * 60 + mm
            jogos.append(LiveSpec("jogo_ao_vivo", kick - pre, D, camp, rel, float(diff), mata,
                                  int(rng.random() < 0.85), tracao, float(base), pre, a1, a2))
    return jogos


def gerar_programas(rng: np.random.Generator) -> list[LiveSpec]:
    lives = []
    escala = N_DIAS / 30
    for nome, cfg in PROGRAMAS.items():
        n = max(2, round(cfg["n"] * escala))                  # garante >= 2 episódios
        usados, tentativas = set(), 0
        while len(usados) < n and tentativas < 5000:
            tentativas += 1
            d = int(rng.integers(N_DIAS))
            if (DATA_INICIO + timedelta(days=d)).weekday() not in cfg["dias"]:
                continue
            h = int(rng.choice(cfg["horas"]))
            # 1 episódio/dia por programa (outros_programas pode repetir no dia em horas distintas)
            chave = (d, h) if nome == "outros_programas" else (d,)
            if chave in usados:
                continue
            usados.add(chave)
            mm = 30 if rng.random() < 0.2 else 0
            dur = int(np.clip(rng.triangular(60, 110, 240), 60, 240))
            rel = float(rng.beta(2, 3))                       # relevância da pauta do dia
            tracao = float(np.clip(0.5 * rel + 0.5 * rng.beta(2, 3), 0, 1))
            base = cfg["base"] * (0.8 + 0.5 * rel) * rng.lognormal(0, 0.20)
            lives.append(LiveSpec(nome, d * 1440 + h * 60 + mm, dur, "geral", rel, 0.0, 0, 1,
                                  tracao, float(base)))
    return lives


def gerar_reprises(rng: np.random.Generator, jogos: list[LiveSpec]) -> list[LiveSpec]:
    """Cada reprise reexibe um jogo (dia seguinte, 90-180 min); herda campeonato/relevância."""
    cand = [g for g in jogos if g.kickoff // 1440 < N_DIAS - 1]
    k = min(N_REPRISES, len(cand))
    escolhidos = rng.choice(len(cand), size=k, replace=False)
    out = []
    for i in escolhidos:
        g = cand[int(i)]
        dia = g.kickoff // 1440 + 1
        h = int(rng.choice([8, 9, 10, 11, 12, 14, 15, 18, 19, 20, 21]))
        mm = int(rng.choice([0, 30]))
        base = (4500 * (0.6 + 0.8 * g.rel) * (0.6 + 0.4 * LIGAS[g.campeonato]["fator"])
                * rng.lognormal(0, 0.20))
        tracao = float(np.clip(0.7 * g.tracao + 0.3 * rng.beta(2, 3), 0, 1))
        out.append(LiveSpec("reprise", dia * 1440 + h * 60 + mm, int(rng.integers(90, 181)),
                            g.campeonato, g.rel, g.forca_diff, g.mata_mata, 0, tracao,
                            float(base), origem=g))
    return out


def montar_agenda(rng):
    jogos = gerar_jogos(rng)
    lives = jogos + gerar_programas(rng) + gerar_reprises(rng, jogos)
    lives.sort(key=lambda s: s.start_abs)
    for i, s in enumerate(lives, 1):
        s.live_id = f"live_{i:04d}"
    for s in lives:  # reprise fica no mesmo grupo de split do jogo de origem
        s.grupo = s.origem.live_id if s.origem else s.live_id
    # nº de jogos "em andamento" por minuto absoluto (usado p/ concorrencia_nivel)
    play = np.zeros((N_DIAS + 3) * 1440, dtype=int)
    for s in lives:
        if s.tipo == "jogo_ao_vivo":
            play[s.kickoff:s.kickoff + s.match_len] += 1
    return lives, play


# ----------------------------------------------------------------------------
# 3. SIMULAÇÃO MINUTO A MINUTO (estágio 2)
# ----------------------------------------------------------------------------
def mult_hora(h: int) -> float:
    if h < 9:  return 0.75
    if h < 12: return 0.88
    if h < 17: return 0.97
    if h < 23: return 1.10
    return 0.85


def _kernel_add(arr, m, amp, tau, rise=True):
    """Soma um impulso (subida rápida + decaimento exponencial) a partir do minuto m."""
    d = np.arange(len(arr) - m)
    k = np.exp(-d / tau)
    if rise:
        k = k * (1 - np.exp(-(d + 1) / 1.5))
    arr[m:] += amp * k


def simular_eventos_jogo(s: LiveSpec, rng, D):
    """Gols, pênaltis, expulsões, chances claras; devolve arrays por minuto."""
    kick, fh_end = s.pre, s.pre + 45 + s.a1
    ht_end = fh_end + 15
    sh_end = ht_end + 45 + s.a2
    fase = np.zeros(D, int)                 # 0 pré | 1 1ºT | 2 intervalo | 3 2ºT | 4 pós
    fase[kick:fh_end], fase[fh_end:ht_end], fase[ht_end:sh_end], fase[sh_end:] = 1, 2, 3, 4
    play = np.concatenate([np.arange(kick, fh_end), np.arange(ht_end, sh_end)])
    play_set = set(play.tolist())

    share = float(np.clip(0.55 + 0.35 * s.forca_diff, 0.15, 0.85))  # chance de gol do mandante
    goals: dict[int, int] = {}
    n_g = min(int(rng.poisson(2.7)), len(play))
    w = np.linspace(0.8, 1.3, len(play))                            # mais gols no fim
    for m in rng.choice(play, size=n_g, replace=False, p=w / w.sum()):
        goals[int(m)] = 1 if rng.random() < share else -1

    ev = np.zeros(D, int)                   # 0 nenhum | 1 chance | 2 expulsão | 3 pênalti | 4 gol
    for m in rng.choice(play, size=int(rng.poisson(5)), replace=True):
        ev[m] = 1
    for m in rng.choice(play, size=int(rng.poisson(0.22)), replace=True):
        ev[m] = 2
    for m in rng.choice(play, size=int(rng.poisson(0.30)), replace=True):
        ev[m] = 3
        if rng.random() < 0.76 and (m + 1) in play_set and (m + 1) not in goals:
            goals[int(m) + 1] = 1 if rng.random() < share else -1   # pênalti convertido
    gol_sinal = np.zeros(D, int)
    for m, sg in goals.items():
        ev[m] = 4
        gol_sinal[m] = sg
    placar = np.cumsum(gol_sinal)
    gols = np.cumsum(np.abs(gol_sinal))
    return fase, ev, placar, gols, (kick, fh_end, ht_end, sh_end)


def simular_live(s: LiveSpec, play_count: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    D = s.dur
    t = np.arange(D)
    abs_idx = s.start_abs + t
    data = DATA_INICIO + timedelta(days=int(s.start_abs // 1440))
    wd, hora = data.weekday(), int((s.start_abs % 1440) // 60)
    feriado = int(data in FERIADOS)
    jogo = s.tipo == "jogo_ao_vivo"

    # ---- eventos de jogo e estrutura de fases ----
    fase = np.zeros(D, int); ev = np.zeros(D, int)
    placar = np.zeros(D, int); gols = np.zeros(D, int)
    view_bump = np.zeros(D); like_boost = np.zeros(D)

    if jogo:
        fase, ev, placar, gols, (kick, fh_end, ht_end, sh_end) = simular_eventos_jogo(s, rng, D)
        AMP = {1: .04, 2: .07, 3: .10, 4: .22}
        TAU = {1: 3, 2: 8, 3: 6, 4: 9}
        WL = {1: .25, 2: .40, 3: .60, 4: 1.0}
        for m in np.flatnonzero(ev > 0):
            c = int(ev[m]); amp = AMP[c] * (0.6 + 0.8 * s.rel)
            if c == 4:  # gol que empata/vira/aperta pesa mais; goleada pesa menos
                amp *= 1.2 if abs(placar[m]) <= 1 else (0.7 if abs(placar[m]) >= 3 else 1.0)
            _kernel_add(view_bump, m, amp, TAU[c])
            _kernel_add(like_boost, m, WL[c], 6, rise=False)

        # curva-base: pré sobe | 1ºT | intervalo cai | 2ºT | pós decai
        tm = np.zeros(D)
        p = t[:kick] / kick
        tm[:kick] = 0.18 + 0.50 * p ** 1.6
        m1 = np.arange(fh_end - kick)
        tm[kick:fh_end] = (0.68 + 0.32 * (1 - np.exp(-(m1 + 1) / 6))) * (1 + 0.0011 * m1)
        tm[fh_end:ht_end] = 0.80
        m2 = np.arange(sh_end - ht_end)
        tm[ht_end:sh_end] = 1.0 + 0.0008 * m2
        fin = slice(sh_end - 15, sh_end)                      # final dramático (jogo apertado)
        tm[fin] *= 1 + 0.10 * np.linspace(0, 1, 15) * (np.abs(placar[fin]) <= 1)
        em_jogo = (fase == 1) | (fase == 3)
        tm[em_jogo] *= np.clip(1 - 0.06 * np.maximum(np.abs(placar[em_jogo]) - 1, 0), 0.8, 1)
        npost = D - sh_end
        tau = max(npost / 3.2, 8)
        tm[sh_end:] = 0.80 * (0.85 + 0.3 * s.rel) * np.exp(-np.arange(npost) / tau) + 0.04
        if not s.estudio:                                     # sem estúdio: pré/pós mais fracos
            tm[(fase == 0) | (fase == 4)] *= 0.85
        pad = np.pad(tm, 1, mode="edge")                      # suaviza transições
        tmpl = 0.25 * pad[:-2] + 0.5 * pad[1:-1] + 0.25 * pad[2:]
    elif s.tipo == "reprise":
        tmpl = (0.6 + 0.4 * (1 - np.exp(-(t + 1) / 5))) * (1 - 0.45 * t / D)
        for m in rng.integers(0, D, size=int(rng.poisson(D / 50))):
            _kernel_add(view_bump, int(m), rng.uniform(.05, .18), rng.uniform(5, 10))
    else:  # programas de estúdio
        ramp = 0.45 + 0.55 * (1 - np.exp(-(t + 1) / 5))
        osc = 1 + 0.06 * np.sin(2 * np.pi * t / rng.uniform(40, 70) + rng.uniform(0, 2 * np.pi))
        taper = np.where(t >= D - 10, 0.7 + 0.3 * (D - 1 - t) / 10, 1.0)
        tmpl = ramp * osc * taper
        for m in rng.integers(0, D, size=int(rng.poisson(D / 70))):   # momentos "virais"
            m = int(m); tau = rng.uniform(6, 14)
            _kernel_add(view_bump, m, rng.uniform(.10, .35), tau)
            _kernel_add(like_boost, m, 0.6, 6, rise=False)

    # ---- concorrência: jogos simultâneos no dataset + concorrente externo (blocos de 60 min) ----
    own = np.zeros(D, int)
    if jogo:
        own[(fase == 1) | (fase == 2) | (fase == 3)] = 1
    outros = np.minimum(play_count[abs_idx] - own, 2)
    p_ext = 0.15 + 0.15 * (17 <= hora <= 22) + 0.10 * (wd >= 5)
    ext = np.repeat(rng.random(D // 60 + 1) < p_ext, 60)[:D].astype(int)
    conc = np.clip(ext + outros, 0, 2)

    # ---- espectadores ----
    mult_dia = (MULT_DIA_JOGO if jogo else MULT_DIA_PROG)[wd]
    mult = (mult_dia * mult_hora(hora) * (1.10 if feriado else 1.0)
            * MULT_CONC[conc] * (0.85 + 0.5 * s.tracao))
    eps = np.zeros(D); e = rng.normal(0, 0.015, D)
    for i in range(1, D):
        eps[i] = 0.92 * eps[i - 1] + e[i]                     # ruído AR(1) multiplicativo
    viewers = s.base * tmpl * (1 + view_bump) * mult * np.exp(eps) * (1 + rng.normal(0, .008, D))
    viewers = np.maximum(np.rint(viewers).astype(int), 1)
    delta = np.diff(viewers, prepend=viewers[0])

    # ---- gatilhos de like/inscrição/compartilhamento e contador de meta na tela ----
    if jogo:
        rate = np.where((fase == 1) | (fase == 3), 1 / 50, 1 / 22) * (1.0 if s.estudio else 0.5)
    else:
        rate = np.full(D, 1 / 45 if s.tipo == "reprise" else 1 / 20)
    starts = rng.random(D) < rate
    for m in np.flatnonzero(ev == 4):                          # pós-gol: pedido de like frequente
        if rng.random() < 0.25:
            starts[min(m + int(rng.integers(1, 4)), D - 1)] = True
    st = starts.astype(float)
    trig_eff = np.minimum(np.convolve(st, [1.0, .9, .7, .5, .3])[:D], 1.5)
    gatilho = (np.convolve(st, np.ones(5))[:D] > 0)           # pedido nos últimos 5 min (inclui atual)

    cont = np.zeros(D, bool)
    pos = int(rng.integers(5, 40))
    while pos < D:
        dur = int(rng.integers(10, 36))
        no_jogo = jogo and np.isin(fase[pos:pos + dur], (1, 3)).any()
        if not (no_jogo and rng.random() < 0.7):               # contador raro durante a bola rolando
            cont[pos:pos + dur] = True
        pos += dur + int(rng.integers(20, 90))

    # ---- likes e inscritos (Poisson com sobredispersão; cumsum => monotônico) ----
    tracao_f = 0.8 + 0.4 * s.tracao
    lam_l = (viewers * RATE_LIKE.get(s.tipo, .0018) * (1 + 1.6 * trig_eff) * (1 + 0.7 * cont)
             * (1 + 1.3 * like_boost) * tracao_f)
    lam_s = (viewers * RATE_SUB.get(s.tipo, .00016) * (1 + 2.2 * trig_eff) * (1 + 0.9 * cont)
             * (1 + 0.8 * like_boost) * tracao_f + 0.004 * np.maximum(delta, 0))
    d_likes = rng.poisson(lam_l * rng.gamma(30, 1 / 30, D))
    d_subs = rng.poisson(lam_s * rng.gamma(30, 1 / 30, D))
    engaj = (d_likes + 3 * d_subs) / viewers * 1000            # interações ponderadas por mil espectadores

    # ---- "minutos desde ..." (sentinela CAP_MIN) ----
    def desde(mask):
        ultimo = np.maximum.accumulate(np.where(mask, t, -10 ** 9))
        return np.minimum(t - ultimo, CAP_MIN)

    nomes_ev = np.array(["nenhum", "chance_clara", "expulsao", "penalti", "gol"])
    return pd.DataFrame({
        "live_id": s.live_id, "data_live": data, "minuto_live": t, "dia_semana": wd,
        "hora_inicio": hora, "feriado": feriado, "tipo_live": s.tipo, "esporte": "futebol",
        "campeonato": s.campeonato, "relevancia_confronto": round(s.rel, 3),
        "fase_mata_mata": s.mata_mata, "diferenca_forca_times": round(s.forca_diff, 3),
        "estudio_flag": s.estudio, "espectadores_atuais": viewers, "delta_1m": delta,
        "engajamento_minuto": np.round(engaj, 3),
        "likes_acumulados": np.cumsum(d_likes), "delta_likes_1m": d_likes,
        "inscritos_acumulados": np.cumsum(d_subs), "delta_inscritos_1m": d_subs,
        "gatilho_5m": gatilho.astype(int), "contador_tela_flag": cont.astype(int),
        "minutos_desde_gatilho_ou_contador": desde(gatilho | cont),
        "placar_diferenca": placar, "qtd_gols_ate_o_momento": gols,
        "evento_critico_tipo": nomes_ev[ev], "minutos_desde_evento_critico": desde(ev > 0),
        "concorrencia_nivel": conc, "tracao_social_previa": round(s.tracao, 3),
    })


# ----------------------------------------------------------------------------
# 4. PÓS-PROCESSAMENTO, VALIDAÇÃO, SPLIT
# ----------------------------------------------------------------------------
def gerar_dataset(seed: int = 42):
    rng = np.random.default_rng(seed)
    lives, play = montar_agenda(rng)
    df = pd.concat([simular_live(s, play, rng) for s in lives], ignore_index=True)

    g = df.groupby("live_id", sort=False)["espectadores_atuais"]
    # médias móveis só com passado (sem vazamento); min_periods=1 => sem NaN
    df["media_movel_5m"] = g.transform(lambda x: x.rolling(5, min_periods=1).mean()).round(1)
    df["media_movel_10m"] = g.transform(lambda x: x.rolling(10, min_periods=1).mean()).round(1)
    df["espectadores_t_mais_5m"] = g.shift(-5)               # NaN apenas nos 5 últimos min da live
    df["pico_final_live"] = g.transform("max")               # alvo global da live (NÃO usar como feature)
    df = df[COLUNAS]

    resumo = pd.DataFrame([{"live_id": s.live_id, "grupo_split": s.grupo, "tipo_live": s.tipo,
                            "campeonato": s.campeonato, "data_live": DATA_INICIO + timedelta(days=int(s.start_abs // 1440)),
                            "duracao_min": s.dur} for s in lives])
    resumo = resumo.merge(df.groupby("live_id")["pico_final_live"].first().reset_index(), on="live_id")
    return df, resumo


def validar(df: pd.DataFrame, resumo: pd.DataFrame):
    """Checagens de consistência das regras de negócio."""
    assert (df.groupby("live_id")["likes_acumulados"].diff().fillna(0) >= 0).all(), "likes não monotônicos"
    assert (df.groupby("live_id")["inscritos_acumulados"].diff().fillna(0) >= 0).all(), "inscritos não monotônicos"
    nan_ok = {"espectadores_t_mais_5m"}
    assert df.drop(columns=nan_ok).isna().sum().sum() == 0, "NaN inesperado"
    assert df["espectadores_t_mais_5m"].isna().sum() == 5 * df["live_id"].nunique()
    assert (df["esporte"] == "futebol").all()
    jg = resumo[resumo.tipo_live == "jogo_ao_vivo"]
    assert jg.groupby(["data_live", "campeonato"]).size().max() == 1, "mais de 1 jogo/dia/campeonato"
    d = resumo.set_index("tipo_live")["duracao_min"]
    assert jg.duracao_min.between(180, 360).all()
    assert resumo[resumo.tipo_live == "reprise"].duracao_min.between(90, 180).all()
    prog = resumo[~resumo.tipo_live.isin(["jogo_ao_vivo", "reprise"])]
    assert prog.duracao_min.between(60, 240).all()
    assert (resumo.groupby("tipo_live").size() >= 2).all()


def split_por_live(resumo: pd.DataFrame, frac=(0.70, 0.15, 0.15), seed: int = 42) -> dict[str, set]:
    """Split treino/val/teste POR LIVE (grupo), estratificado por tipo_live.
    Reprises ficam no mesmo bloco do jogo de origem (evita vazamento por conteúdo repetido)."""
    rng = np.random.default_rng(seed)
    grupos = resumo.groupby("grupo_split").agg(tipo=("tipo_live", "min")).reset_index()
    # o tipo do grupo é o do "dono" (jogo_ao_vivo vence reprise por ordem alfabética: 'j' < 'r')
    out = {"treino": set(), "validacao": set(), "teste": set()}
    for _, sub in grupos.groupby("tipo"):
        ids = sub["grupo_split"].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids); n_tr = int(round(frac[0] * n)); n_va = int(round(frac[1] * n))
        parts = {"treino": ids[:n_tr], "validacao": ids[n_tr:n_tr + n_va], "teste": ids[n_tr + n_va:]}
        for k, v in parts.items():
            out[k].update(resumo.loc[resumo.grupo_split.isin(v), "live_id"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--saida", default="saida_cazetv")
    a = ap.parse_args()
    out = Path(a.saida); out.mkdir(parents=True, exist_ok=True)

    df, resumo = gerar_dataset(a.seed)
    validar(df, resumo)

    df.to_csv(out / "dataset_lives_minuto.csv", index=False)
    resumo.to_csv(out / "lives_resumo.csv", index=False)
    try:
        df.to_parquet(out / "dataset_lives_minuto.parquet", index=False)
    except Exception as ex:  # pyarrow/fastparquet ausente
        print(f"[aviso] Parquet não salvo ({ex}). Instale: pip install pyarrow")

    # ---------------- resumo ----------------
    print(f"\nLinhas (minutos): {len(df):,} | Lives: {df.live_id.nunique()} | "
          f"Período: {df.data_live.min()} -> {df.data_live.max()}")
    por_tipo = df.groupby("tipo_live").agg(lives=("live_id", "nunique"), linhas=("live_id", "size"),
                                           audiencia_media=("espectadores_atuais", "mean"))
    por_tipo["dur_media_min"] = resumo.groupby("tipo_live")["duracao_min"].mean()
    por_tipo["pico_medio"] = resumo.groupby("tipo_live")["pico_final_live"].mean()
    print("\n", por_tipo.round(0).sort_values("audiencia_media", ascending=False).to_string())
    print("\nJogos por campeonato:\n", resumo[resumo.tipo_live == "jogo_ao_vivo"].campeonato.value_counts().to_string())

    sp = split_por_live(resumo, seed=a.seed)
    assert not (sp["treino"] & sp["teste"]) and not (sp["treino"] & sp["validacao"]) and not (sp["validacao"] & sp["teste"])
    print("\nSplit por live_id (sem vazamento):")
    for k, ids in sp.items():
        print(f"  {k:<9}: {len(ids):>3} lives | {df.live_id.isin(ids).sum():>6,} linhas")
    print(f"\nArquivos salvos em: {out.resolve()}")


if __name__ == "__main__":
    main()
