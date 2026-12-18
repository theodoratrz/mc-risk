// The dashboard's GraphQL operations. `npm run codegen` types them from ../api/src/schema.graphql.
import { graphql } from "./gql";

graphql(`
  fragment ReportFields on Report {
    paths
    mean { value hex }
    variance { value hex }
    stdError { value hex }
    shiftComponents
    tailValuesKept
    tails { confidence size var { value hex } cvar { value hex } }
    raw
    verified
  }
`);

graphql(`
  fragment RunSummaryFields on Run {
    id
    name
    status
    job
    paths
    seed
    shardCount
    round
    widen
    chaos
    error
    createdAt
    finishedAt
    elapsedSeconds
    progress { queued running done failed }
    report { ...ReportFields }
  }
`);

graphql(`
  fragment ShardEventFields on ShardEvent {
    id
    runId
    shard
    round
    attempt
    kind
    worker
    detail
    at
  }
`);

export const RunsQuery = graphql(`
  query Runs($limit: Int, $status: RunStatus) {
    runs(limit: $limit, status: $status) { ...RunSummaryFields }
  }
`);

export const RunQuery = graphql(`
  query Run($id: ID!) {
    run(id: $id) {
      ...RunSummaryFields
      shards { index round status attempts worker bytes seconds error startedAt finishedAt }
      events { ...ShardEventFields }
    }
  }
`);

export const BacktestQuery = graphql(`
  query Backtest {
    backtest {
      id name dataFile dataSha256 assets notional window confidence paths seed createdAt
      models {
        model days breaches expected kupiecP last250Breaches zone
        series { date var pnl breach }
      }
    }
  }
`);

export const ShardEventsSubscription = graphql(`
  subscription ShardEvents {
    shardEvents { ...ShardEventFields }
  }
`);

export const RunUpdatedSubscription = graphql(`
  subscription RunUpdated {
    runUpdated { id status round }
  }
`);
