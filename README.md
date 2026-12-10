# Tugas4_Citra

## Metode klasik

Jalankan training dan evaluasi dari root repository dengan `uv`:

```powershell
uv run python -m tugas4.classic_rps.train --data data/rock-paper-scissors
uv run python -m tugas4.classic_cards.train --data data/playing-cards
uv run python -m tugas4.eval.classic_eval rps --data data/rock-paper-scissors
uv run python -m tugas4.eval.classic_eval cards --data data/playing-cards
```