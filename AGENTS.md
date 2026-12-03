# PlantIQ repository guidance

- Keep operational APIs in FastAPI and migrations in PostgreSQL unless an architectural decision documents a change.
- Check permissions and nursery scope before accessing operational data. Derive actors from verified identity.
- Keep existing client contracts compatible when making additive changes. Confirm external Supabase schema assumptions before migration.
- Record actual evidence and distinguish model outputs, heuristics, field observations, and missing data. Use no production credentials in tests.
- Use only project-trained model weights and local inference. Open-source libraries and model architectures are acceptable. Exclude hosted inference, third-party pretrained weights, and external model fallbacks.
- Run the checks in [docs/TESTING_STRATEGY.md](docs/TESTING_STRATEGY.md) and update the [implementation matrix](docs/FEATURE_IMPLEMENTATION_MATRIX.md) for changes to milestone status.
