-- The pipeline's state: one row per run, one per shard, every shard event, and
-- the merged report. Workers and the coordinator write it; the GraphQL server
-- reads it and listens on the shard_events channel for the dashboard's live
-- view.

create table runs (
  id          uuid primary key default gen_random_uuid(),
  name        text not null,
  job         text not null,                 -- the job file (include/mcr/risk_io.hpp)
  paths       bigint not null,
  seed        bigint not null,
  shards      int not null check (shards > 0),
  round       int not null default 0,        -- bumped when a missed pivot widens the plan
  widen       text not null default '',      -- --widen list for the current round
  chaos       jsonb not null default '{}',   -- {"3": "crash"}: shard 3 fails its first attempt
  status      text not null default 'queued'
              check (status in ('queued', 'running', 'merging', 'done', 'failed')),
  error       text,
  created_at  timestamptz not null default now(),
  finished_at timestamptz
);

create table shards (
  run_id      uuid not null references runs on delete cascade,
  idx         int not null,
  round       int not null default 0,
  status      text not null default 'queued'
              check (status in ('queued', 'running', 'done', 'failed')),
  attempts    int not null default 0,        -- deliveries that started work, this round
  worker      text,
  object      text,                          -- shard file in the bucket
  bytes       bigint,
  seconds     double precision,
  error       text,
  started_at  timestamptz,
  finished_at timestamptz,
  primary key (run_id, idx)
);

create table shard_events (
  id      bigserial primary key,
  run_id  uuid not null references runs on delete cascade,
  idx     int not null,
  round   int not null,
  attempt int not null,
  kind    text not null
          check (kind in ('started', 'done', 'failed', 'lost', 'dead', 'duplicate')),
  worker  text,
  detail  text,
  at      timestamptz not null default now()
);
create index shard_events_run on shard_events (run_id, id);

-- The merged report, as mcr_risk prints it: each value in decimal and in hex
-- (the exact bits, to compare runs).
create table reports (
  run_id           uuid primary key references runs on delete cascade,
  paths            bigint not null,
  mean             double precision not null,
  mean_hex         text not null,
  variance         double precision not null,
  variance_hex     text not null,
  std_error        double precision not null,
  std_error_hex    text not null,
  shift_components int not null,
  tail_values_kept bigint not null,
  raw              text not null,
  -- coordinator --verify: whether a one-process run printed the same report;
  -- null when the run was not checked
  verified         boolean
);

create table tails (
  run_id     uuid not null references runs on delete cascade,
  confidence double precision not null,
  size       bigint not null,
  var        double precision not null,
  var_hex    text not null,
  cvar       double precision not null,
  cvar_hex   text not null,
  primary key (run_id, confidence)
);

create function notify_shard_event() returns trigger language plpgsql as $$
begin
  perform pg_notify('shard_events', row_to_json(new)::text);
  return new;
end $$;

create trigger shard_events_notify after insert on shard_events
  for each row execute function notify_shard_event();

create function notify_run_update() returns trigger language plpgsql as $$
begin
  perform pg_notify('run_updates',
                    json_build_object('id', new.id, 'status', new.status, 'round', new.round)::text);
  return new;
end $$;

create trigger runs_notify after insert or update on runs
  for each row execute function notify_run_update();
