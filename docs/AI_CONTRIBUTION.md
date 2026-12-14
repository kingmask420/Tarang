# How Tarang was built: human + AI

This project is open about how it was made.

**Project lead (human):** set the research direction (radio-only 3D sensing with WiFi, cellular
and radar on low-cost edge hardware), owns the hardware and the real-world experiments, and
decides what is published.

**Claude (Anthropic's AI model) contributed end to end:**

- a literature survey and gap analysis, including a multi-agent review of the related open-source
  project RuView;
- the system architecture and most of the code: parsers, the LTE receiver, DSP, mapping,
  tracking, ML models, server, dashboard and tests;
- the physics simulator and the benchmark protocols;
- independent code review, using a separate agent that had not seen the code being written;
- training and evaluating the first models, and writing these documents.

**How correctness is protected:**

- Every claim in the docs is tied to a test or a benchmark command.
- Simulated results are labelled as simulated everywhere.
- Real-world results only come from real captures.

**AI in this repository.** Contributions made with AI assistance are welcome under the same
rules as any other: tests, reproducible numbers, and honest labels. Please mention AI
assistance in your pull request description.
