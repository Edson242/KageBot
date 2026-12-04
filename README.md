# KageBot

Bot para **Robocode Tank Royale 1.4.0** em Python 3.10+, com motor tático, simulador local, pipeline de treinamento e runner oficial em Java.

## Estrutura

- `engine/`: módulos do bot (`brain.py`, `evolution.py`, `predator.py`, `nemesis.py`, `performance.py`, `league.py`, `adapter.py`)
- `simulator.py`: simulador local determinístico para testes rápidos e otimização
- `train.py`, `nemesis_lab.py`, `performance_lab.py`: scripts de busca genética, ablação e ajuste de parâmetros
- `official.py`, `nemesis_official.py`, `performance_official.py`: benchmarks usando o Battle Runner oficial do Tank Royale
- `official-runner/`: projeto Maven/Java que executa o `BattleRunner` em modo headless
- `build_bots.py`: gera pacotes prontos para carregar na GUI do Robocode Tank Royale
- `tests/`: testes unitários

## Requisitos

- Python 3.10+
- JDK 17+ e Maven (apenas para o runner oficial)

## Instalação

Para rodar testes e treino local:

```bash
python -m pip install -r requirements_lab.txt
```

Para rodar os bots no Robocode Tank Royale:

```bash
python -m pip install -r requirements.txt
```

## Testes

```bash
python -m unittest discover -s tests -v
```

## Gerar bots para a GUI

```bash
python build_bots.py --out bots
```

Para gerar uma variante específica:

```bash
python -c "from build_bots import build_bot; build_bot('bots', 'KageBotPerfBalanced', 'PerfBalanced')"
```

Depois, aponte a pasta `bots` como *Bot Root Directory* no Robocode Tank Royale.

## Treino local

```bash
python -u performance_lab.py --preset smoke --out runs/smoke --workers 2
python -u performance_lab.py --preset intensive --out runs/intensive --workers 2
```

Presets disponíveis: `smoke`, `standard`, `intensive`, `marathon`, `ultra`.

Para acompanhar o progresso de um treino em andamento:

```bash
python progress.py --out runs/intensive --preset intensive
```

## Benchmark oficial

```bash
mvn -B -f official-runner/pom.xml compile
python -u performance_official.py --phase smoke --rounds 3 --repeats 1 --out runs/official_smoke
python -u performance_official.py --phase full --rounds 20 --repeats 2 --candidates runs/intensive/candidates.json --out runs/official_full
```
