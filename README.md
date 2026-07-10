# ZORZA — planowanie trajektorii unikania śmieci kosmicznych

Szkielet modułu trajektorii: korytarz orbitalny (RTN) + strefy wykluczenia + optymalizacja NLP.

## Struktura

```
zorza/
├── models/       # stany, śmieci, plan trajektorii
├── dynamics/     # propagacja orbity, równania CW
├── planning/     # korytarz, koszty, planner NLP
└── utils/        # układy współrzędnych
```

## Uruchomienie

```bash
pip install -r requirements.txt
python main.py
```

## Kolejne kroki

1. Podłączyć detekcję optyczną → `DebrisObservation` w `models/debris.py`
2. Uzupełnić propagator (J2, drag) w `dynamics/propagator.py`
3. Dokończyć więzy kolizyjne i koszt w `planning/trajectory_planner.py`
4. Dodać warm start między cyklami planowania
