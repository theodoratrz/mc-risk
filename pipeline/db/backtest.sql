-- VaR backtests (mcrpipe/backtest.py): one row per backtest, its summary per
-- model, and every tested day. `create ... if not exists`, so `coordinator
-- init` applies it to a database made before the backtest existed.

create table if not exists backtests (
  id          uuid primary key default gen_random_uuid(),
  name        text not null,
  data_file   text not null,                 -- the price CSV, and its SHA-256
  data_sha256 text not null,
  assets      text[] not null,
  notional    double precision not null,     -- USD held in each asset
  window_days int not null,                  -- calibration window, trading days
  confidence  double precision not null,
  paths       bigint not null,               -- per day, for the gbm model
  seed        bigint not null,
  created_at  timestamptz not null default now()
);

create table if not exists backtest_models (
  backtest_id      uuid not null references backtests on delete cascade,
  model            text not null check (model in ('gbm', 'historical')),
  days             int not null,
  breaches         int not null,
  expected         double precision not null,
  kupiec_p         double precision not null,
  last250_breaches int not null,
  zone             text not null check (zone in ('green', 'yellow', 'red')),
  primary key (backtest_id, model)
);

create table if not exists backtest_days (
  backtest_id uuid not null references backtests on delete cascade,
  model       text not null,
  day         date not null,                 -- the P&L's day; VaR is from the close before
  var         double precision not null,
  pnl         double precision not null,
  breach      boolean not null,
  primary key (backtest_id, model, day)
);
