# Stock Helper (LangChain + LangGraph)

An interactive stock analysis assistant built with **LangChain**, **LangGraph**, **DeepSeek**, and **yfinance**.

The agent:

- Fetches historical prices and OHLC data
- Computes MACD, moving averages, RSI, Bollinger Bands, and ATR
- Pulls recent news for a ticker
- Uses tools + LLM to write concise or detailed analyses based on the user's request
- Maintains multi-turn chat history via LangGraph checkpointers

## Project structure

- `src/`
  - `main.py` – CLI chat entrypoint
  - `agent.py` – agent factory (`create_stock_agent`)
  - `tools.py` – tool functions (prices, indicators, news, time)
  - `middleware.py` – timing middleware for model/tool calls
  - `prompts.py` – system prompt for the agent
  - `__init__.py` – marks `src` as a package
- `notebooks/`
  - `stock_helper_demo.ipynb` – Jupyter demo to try the agent
- `requirements.txt` – Python dependencies
- `.env.example` – example environment variables
- `.gitignore` – standard Python / venv / secrets ignores

## Setup

```bash
git clone <your-repo-url>
cd stock_helper_LangChain

python -m venv .venv
.venv\Scripts\activate  # on Windows

pip install -r requirements.txt
```

Create your `.env` (or `src/.env`) from the example:

```bash
copy .env.example src\\.env
# then edit src/.env and set DEEPSEEK_API_KEY
```

## Running the CLI chat

From the `src` folder (with the virtualenv activated):

```bash
cd src
python main.py
```

You can optionally pass an initial question:

```bash
python main.py "What is AAPL price over the last 6 months?"
```

The agent will then enter an interactive loop. Type `quit` / `exit` / `q` to end.

## Using the Jupyter demo

1. Start Jupyter from the project root:

   ```bash
   jupyter lab
   # or
   jupyter notebook
   ```

2. Open `notebooks/stock_helper_demo.ipynb`.
3. Make sure your `.env` / `src/.env` contains `DEEPSEEK_API_KEY`.
4. Run the cells to:
   - Import and construct the agent
   - Send example queries (price-only, indicator-focused, news-aware, brief vs detailed)

## Notes

- Built with help from an AI coding assistant  
- All code was carefully reviewed, understood and often modified by me  
- Created primarily for learning purposes

