- Yahoo Finance via `yfinance` is the default market-data source when no Financial Datasets API key or x402 wallet is configured. It provides prices, snapshots, current financial metrics, and company facts without an API key. Yahoo data may be incomplete or delayed and current fundamentals are not point-in-time; use a point-in-time provider for rigorous historical tests.
- Optional: a [Financial Datasets](https://financialdatasets.ai) API key, or a Base wallet holding USDC for x402 (`pip install 'aihf[x402]'`). These enable the additional provider-specific data feeds.
- One model API key for the investor agents. Supported providers: Anthropic, OpenAI, DeepSeek, Google, xAI, Kimi, TypeSafe (Jev).

Keys exported in your shell always win over the saved file.
