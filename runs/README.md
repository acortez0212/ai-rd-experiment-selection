# Local runs

Use a fresh subdirectory per run. `offline-setup-check/` is the verified fictional example from initial setup. All subdirectories here are ignored by the project's `.gitignore`.

Prediction output and its prompt trace are blind. `scores.json` is evaluation output and includes the revealed fictional outcome; never feed it back into prompts.

Future real runs should record the frozen split, input/configuration hashes, exact model and provider, request settings, time, token/cost counts, failures, and row coverage. Save predictions before opening the answer key. Redact secrets from every artifact.
