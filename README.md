# AI Hedge Fund

This is a proof of concept for an AI-powered hedge fund. The goal of this project is to explore the use of AI to make trading decisions. This project is for **educational** purposes only and is not intended for real trading or investment.

<img width="2400" height="1460" alt="image" src="https://github.com/user-attachments/assets/e3985623-c226-4c1a-a587-e03fb4eca31e" />


Note: the system does not actually make any trades.

[![Twitter Follow](https://img.shields.io/twitter/follow/virattt?style=social)](https://twitter.com/virattt)

## Disclaimer

This project is for **educational and research purposes only**.

- Not intended for real trading or investment
- No investment advice or guarantees provided
- Creator assumes no liability for financial losses
- Consult a financial advisor for investment decisions
- Past performance does not indicate future results

By using this software, you agree to use it solely for learning purposes.

## How to Install

```bash
pipx install aihf
```

(or `uv tool install aihf`, or `pip install aihf` into an environment of your choice)

Then run it from anywhere:

```bash
aihf
```

### API keys

The app asks for keys the first time it needs them and saves them to `~/.hedge-fund/.env` — nothing to configure up front. It needs:

- Free market prices and fundamentals from Yahoo Finance via `yfinance`; no market-data API key is needed. Yahoo historical fundamentals may be revised and are not guaranteed point-in-time.
- One model API key for the investor agents. Supported providers: Anthropic, OpenAI, DeepSeek, Google, xAI, Kimi, TypeSafe (Jev).

To run `discover_buffett_stocks.py` with Gemini, configure `GOOGLE_API_KEY`.

**Start Continuous Auto-Trader** starts a background paper worker that
maintains four independent £25,000 paper sleeves (£100,000 total) under `data/paper/`: US
S&P 500 value stocks (Buffett/Munger), UK FTSE 100 value stocks
(Buffett/Graham, with London quotes reported in GBP), AI and semiconductor
leaders (Cathie Wood/Munger), and quality dividend stocks (Graham/Buffett).
USD-denominated stocks and benchmarks are converted to GBP with Yahoo Finance
GBPUSD=X rates; London quotes are normalized from GBp to GBP by yfinance.
The US and UK value screens require ROE above 15%, positive free cash flow,
trailing P/E no higher than 25, and debt/equity at or below 0.50. The AI
screen requires positive revenue growth and operating margin. Dividend
discovery checks live FTSE 100 constituents and the configured UK/US dividend
payers, then ranks companies with at least 3% yield, payout no higher than 75%,
and positive free cash flow. Held dividend stocks automatically reinvest
eligible payouts into fractional shares of the same stock at its latest GBP
close; reinvestments are recorded in the sleeve ledger. All model calls use
Gemini 3.5 Flash Lite, paced four seconds apart. The Performance Tracker shows
combined NAV against the £100,000 baseline, individual sleeve cards, holdings,
signals, trade history, and dividends reinvested in GBP.

The dashboard and the scheduled GitHub Actions workflow share the tracked
`data/paper/` ledgers by default. The workflow runs one four-sleeve cycle at
21:30 UTC on weekdays; configure the repository's `GOOGLE_API_KEY` Actions
secret to enable Gemini. Manual runs are available from the Actions tab. Set
`HEDGE_FUND_PAPER_DIR` to override the dashboard's local paper directory.

The worker can also be started from a checkout with:

```bash
poetry run python buffett_auto_runner.py --continuous --top 10
```

Press **Stop Continuous Auto-Trader** in the dashboard or send SIGTERM to
stop it cleanly. All orders use the simulated paper broker; no live trades
are placed. Yahoo Finance fundamentals are current and may be restated, so
this discovery screen is not point-in-time historical data.

Keys exported in your shell always win over the saved file.

## How to Run

### Interactive app

```bash
aihf
```

With no arguments, this launches the interactive terminal app. It has two modes:

- **Paper trading** — your funds, each with a ledger of real market days and fake money. Highlight a fund to see what its next run will do; press enter to run it through the next completed session (an approval step shows the exact decision about to execute before anything trades), `s` for its full session history, `h`/`r` for the kill switch. Build a new fund from the same list: strategies, capital, cadence, tickers, and it is live. Every session is appended to a hash-chained ledger in `~/.hedge-fund/paper/<name>/`, so NAV is a track record, not a reset.
- **Backtesting** — replay a fund over history and watch its equity curve draw against its benchmark. Results are saved to `~/.hedge-fund/research/`. Fund definitions live in `~/.hedge-fund/mandates/` and carry no tickers; you pick the universe per backtest.

### Browser dashboard

The touch-friendly Streamlit dashboard wraps the same backtest and simulated paper-trading engine:

```bash
poetry install
poetry run streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port 8501
```

In Codespaces, open forwarded port **8501**. Set `GOOGLE_API_KEY` in Codespaces secrets or `.env` to run Gemini agents. Paper mode only uses the simulated broker; it does not place live trades.


## Development

```bash
git clone https://github.com/virattt/ai-hedge-fund.git
cd ai-hedge-fund
poetry install
poetry run aihf
poetry run pytest hedge_fund
```

## How to Contribute

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Push to the branch
5. Create a Pull Request

**Important**: Please keep your pull requests small and focused. This will make it easier to review and merge.

## Feature Requests

If you have a feature request, please open an [issue](https://github.com/virattt/ai-hedge-fund/issues) and make sure it is tagged with `enhancement`.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
