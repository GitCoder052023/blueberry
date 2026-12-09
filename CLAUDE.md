# Blueberry: rules for any Claude session working here

1. **Read `PROJECT_BIBLE.md` first**, at least §0, §1 and §3. It is the single source of truth. §1 holds the current state and the next action.
2. **Keep the bible current.** After every meaningful milestone or realism-scorecard round:
   - Update §1 (state and next action) and §15 (changelog).
   - Commit on `main` with the message `docs(bible): …`.
   - Run `git push origin main`.

   A fresh agent with no context must be able to resume from the bible alone.
3. **Code work goes on `feat/*` branches,** with a commit after each milestone, merged into `main`. The bible itself goes directly on `main`.
4. **We are in Phase A** (world realism) until the stop rule in bible §8.4 is met. Do not build the Claude-agent interface (Phase B) before then.
5. **Every physiological number needs a citation key** from `validation/sources.yaml`, or a `calibrated` label naming what it was tuned against. Never loosen a realism target to make it pass, unless a better source justifies the change and the commit says so.
6. **Never read anything under `data/restricted/`.** That is credentialed clinical data, and its agreement forbids sending it to LLM services. Never commit it.
7. **Do not copy text from guidelines or papers.** Encode values and rules in our own words, with citations.
8. **Determinism:** all randomness uses explicitly passed, seeded generators.
9. **Environment:** use `uv` with Python 3.12 (`.venv/`). Run tests with `uv run pytest`.
