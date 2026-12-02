#include <functional>
#include <lacam2.hpp>

#include "gtest/gtest.h"

// empty-8-8: vertex index = 8 * y + x
static const auto EMPTY = "./assets/empty-8-8.map";
static uint xy(uint x, uint y) { return 8 * y + x; }

static std::shared_ptr<TemporalNetwork> make_stn(const Instance& ins,
                                                 const std::string& text)
{
  std::istringstream is(text);
  return std::make_shared<TemporalNetwork>(is, ins);
}

static Instance make_ins(const std::vector<uint>& starts,
                         const std::vector<std::vector<uint> >& seqs)
{
  return Instance(EMPTY, starts, seqs);
}

static std::string get_info(const std::string& info, const std::string& key)
{
  std::istringstream is(info);
  std::string line;
  while (std::getline(is, line))
    if (line.rfind(key + "=", 0) == 0) return line.substr(key.size() + 1);
  return "";
}

// drop then pickup on the same cell, at least 5 steps apart (processing):
// the robot has to wait, i.e., revisit the same (Q, K)
TEST(STN, wait_on_machine)
{
  const auto X = xy(3, 0);
  auto ins = make_ins({xy(0, 0)}, {{X, X, xy(0, 0)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;

  auto info = std::string();
  const auto sol = solve(ins, info);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  const auto times = replay_events(ins, sol);
  ASSERT_EQ(times[0][0], 3);
  ASSERT_EQ(times[0][1], 8);
  ASSERT_EQ(get_makespan(sol), 11);

  // optimal, with the lower bound from the windows
  auto D = DistTable(ins);
  ASSERT_EQ(get_makespan_lower_bound(ins, D), 11);
  auto info_m = std::string();
  const auto sol_m =
      solve(ins, info_m, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_EQ(get_makespan(sol_m), 11);
  ASSERT_EQ(get_info(info_m, "optimal"), "1");
  auto info_s = std::string();
  const auto sol_s = solve(ins, info_s, 0, nullptr, nullptr, OBJ_MAKESPAN,
                           0.001, WP_RESET_EACH, PRIO_SLACK);
  ASSERT_EQ(get_makespan(sol_s), 11);
  ASSERT_EQ(get_info(info_s, "optimal"), "1");
  ASSERT_EQ(get_info(info_s, "target_makespan"), "11");

  // the solution without waiting violates the STN
  ins.stn = nullptr;
  auto info2 = std::string();
  const auto sol2 = solve(ins, info2);
  ASSERT_EQ(get_makespan(sol2), 6);
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
  ASSERT_FALSE(is_feasible_solution(ins, sol2));
}

// B registers its waypoint at least 3 steps after A
TEST(STN, cross_robot_precedence)
{
  auto ins =
      make_ins({xy(0, 0), xy(7, 7)}, {{xy(3, 0), xy(0, 0)}, {xy(7, 5), xy(7, 7)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n1 0\nconstraints 1\n1 2 3 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;

  auto info = std::string();
  const auto sol =
      solve(ins, info, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  const auto times = replay_events(ins, sol);
  ASSERT_EQ(times[0][0], 3);
  ASSERT_EQ(times[1][0], 6);  // arrived at t=2, waits for A
  ASSERT_EQ(get_makespan(sol), 8);

  // the lower bounds from the travel times and the absolute windows know that
  // B fires at 3 at the earliest (A at 0 at the earliest, plus 3), not at 6
  // (A arrives at 3); the ones with the temporal constraints do
  auto D = DistTable(ins);
  ASSERT_EQ(get_makespan_lower_bound(ins, D), 6);
  ASSERT_EQ(get_sum_of_costs_lower_bound(ins, D), 6 + 5);
  ASSERT_EQ(get_completion_lower_bounds(ins, D), std::vector<int>({6, 8}));

  // same constraint through a free timepoint (e.g., an operation)
  ins.stn = make_stn(ins,
                     "timepoints 3\n0 0\n-1 0\n1 0\n"
                     "constraints 2\n1 2 2 -\n2 3 1 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  ASSERT_EQ(ins.stn->E, 3);
  ASSERT_EQ(ins.stn->D[2][1], -3);
  auto info2 = std::string();
  const auto sol2 =
      solve(ins, info2, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_EQ(replay_events(ins, sol2)[1][0], 6);
}

// agent 0 waits for agent 1, then agent 2 for agent 0: the earliest firing
// times need more than one pass over the agents
TEST(STN, completion_lower_bounds)
{
  auto ins = make_ins({xy(0, 0), xy(7, 7), xy(0, 7)},
                      {{xy(3, 0), xy(0, 0)},
                       {xy(7, 5), xy(7, 7)},
                       {xy(0, 6), xy(0, 7)}});
  // t(0,0) >= t(1,0) + 3, t(2,0) >= t(0,0)
  ins.stn = make_stn(ins,
                     "timepoints 3\n1 0\n0 0\n2 0\n"
                     "constraints 2\n1 2 3 -\n2 3 0 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  // agent 1 fires at 2, agent 0 at 5 (arrived at 3), agent 2 at 5 (at 1)
  const auto C = get_completion_lower_bounds(ins, D);
  ASSERT_EQ(C, std::vector<int>({8, 4, 6}));

  auto info = std::string();
  const auto sol =
      solve(ins, info, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  ASSERT_EQ(get_makespan(sol), 8);  // the bound is tight
  for (uint i = 0; i < ins.N; ++i)
    ASSERT_GE(get_path_cost(sol, i), C[i]);
  ASSERT_GE(get_sum_of_loss(ins, sol), 8 + 4 + 6);

  // slack-based order: same optimum, target makespan = max of the bounds
  auto info_s = std::string();
  const auto sol_s = solve(ins, info_s, 0, nullptr, nullptr, OBJ_MAKESPAN,
                           0.001, WP_RESET_EACH, PRIO_SLACK);
  ASSERT_TRUE(is_feasible_solution(ins, sol_s, 1));
  ASSERT_EQ(get_makespan(sol_s), 8);
  ASSERT_EQ(get_info(info_s, "optimal"), "1");
  ASSERT_EQ(get_info(info_s, "priority"), "slack");
  ASSERT_EQ(get_info(info_s, "target_makespan"), "8");
  ASSERT_EQ(get_info(info, "priority"), "dist");
  ASSERT_EQ(get_info(info, "target_makespan"), "");  // only with slack
  auto info_p = std::string();
  const auto sol_p = solve(ins, info_p, 0, nullptr, nullptr, OBJ_MAKESPAN,
                           0.001, WP_RESET_EACH, PRIO_SLACK_PIBT);
  ASSERT_TRUE(is_feasible_solution(ins, sol_p, 1));
  ASSERT_EQ(get_makespan(sol_p), 8);
  ASSERT_EQ(get_info(info_p, "optimal"), "1");
  ASSERT_EQ(get_info(info_p, "priority"), "slack_pibt");
  ASSERT_EQ(get_info(info_p, "target_makespan"), "8");

  // without STN, the usual lower bounds
  ins.stn = nullptr;
  auto D2 = DistTable(ins);
  const auto C2 = get_completion_lower_bounds(ins, D2);
  ASSERT_EQ(C2, std::vector<int>({6, 4, 2}));
  ASSERT_EQ(get_sum_of_costs_lower_bound(ins, D2), 6 + 4 + 2);
  ASSERT_EQ(get_makespan_lower_bound(ins, D2), 6);
}

// same instance as completion_lower_bounds: target makespan T* = 8
static Instance make_chain_ins()
{
  auto ins = make_ins({xy(0, 0), xy(7, 7), xy(0, 7)},
                      {{xy(3, 0), xy(0, 0)},
                       {xy(7, 5), xy(7, 7)},
                       {xy(0, 6), xy(0, 7)}});
  // t(0,0) >= t(1,0) + 3, t(2,0) >= t(0,0)
  ins.stn = make_stn(ins,
                     "timepoints 3\n1 0\n0 0\n2 0\n"
                     "constraints 2\n1 2 3 -\n2 3 0 -\n");
  return ins;
}

TEST(STN, waypoint_deadlines)
{
  using DL = std::vector<std::vector<int> >;
  auto ins = make_chain_ins();
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  // agent 0 registers by 8 - 3 (it returns in 3); agent 1 by 5 - 3, since
  // agent 0 registers at least 3 later; agent 2 by 8 - 1
  ASSERT_EQ(waypoint_deadlines(ins, D, 8), DL({{5, 8}, {2, 8}, {7, 8}}));

  // without STN, T* = 6: the remaining travel only, T* - rem
  ins.stn = nullptr;
  ASSERT_EQ(waypoint_deadlines(ins, D, 6), DL({{3, 6}, {4, 6}, {5, 6}}));

  // drop then pickup on the same cell, 5 apart: T* = 11, the pickup by
  // 11 - 3, the drop by 8 - 5
  const auto X = xy(3, 0);
  auto ins2 = make_ins({xy(0, 0)}, {{X, X, xy(0, 0)}});
  ins2.stn = make_stn(ins2, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
  ASSERT_TRUE(ins2.stn->valid) << ins2.stn->error;
  auto D2 = DistTable(ins2);
  ASSERT_EQ(get_makespan_lower_bound(ins2, D2), 11);
  ASSERT_EQ(waypoint_deadlines(ins2, D2, 11), DL({{3, 8, 11}}));

  // absolute deadline tighter than T*
  ins2.stn = make_stn(ins2,
                      "timepoints 2\n0 0\n0 1\nconstraints 2\n1 2 5 -\n0 1 - 4\n");
  ASSERT_TRUE(ins2.stn->valid) << ins2.stn->error;
  ASSERT_EQ(waypoint_deadlines(ins2, D2, 11), DL({{3, 8, 11}}));
  ins2.stn = make_stn(ins2,
                      "timepoints 2\n0 0\n0 1\nconstraints 2\n1 2 5 -\n0 1 - 2\n");
  ASSERT_TRUE(ins2.stn->valid) << ins2.stn->error;
  ASSERT_EQ(waypoint_deadlines(ins2, D2, 11), DL({{2, 8, 11}}));
}

// order of the agents along the optimal plan of the chain instance: slack =
// deadline of the next waypoint - (t + distance to it), agents done last
TEST(STN, slack_priorities)
{
  auto ins = make_chain_ins();
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  const auto dl = waypoint_deadlines(ins, D, 8);
  const float DONE = -1e9;
  auto config = [&](std::vector<uint> idx) {
    auto C = Config();
    for (auto k : idx) C.push_back(ins.G.U[k]);
    return C;
  };
  // configuration at t, slack (or DONE), order
  struct Step {
    Config C;
    std::vector<float> slack;
    std::vector<uint> order;
  };
  const auto steps = std::vector<Step>({
      {config({xy(0, 0), xy(7, 7), xy(0, 7)}), {2, 0, 6}, {1, 0, 2}},
      {config({xy(1, 0), xy(7, 6), xy(0, 6)}), {2, 0, 6}, {1, 0, 2}},
      // agent 1 registers: deadline of its final goal
      {config({xy(2, 0), xy(7, 5), xy(0, 6)}), {2, 4, 5}, {0, 1, 2}},
      // agents 1 and 2 tie: order of the parent
      {config({xy(3, 0), xy(7, 6), xy(0, 6)}), {2, 4, 4}, {0, 1, 2}},
      // waiting agents lose one per step
      {config({xy(3, 0), xy(7, 7), xy(0, 6)}), {1, DONE, 3}, {0, 2, 1}},
      // agents 0 and 2 register
      {config({xy(3, 0), xy(7, 7), xy(0, 6)}), {0, DONE, 2}, {0, 2, 1}},
  });
  // slack_pibt, same steps: (T* - slack) / N at the root and at each reached
  // waypoint, i.e., (T* - dl + t + dist) / N with the slack of the table
  // above, +1 per step unless early (as dist), fractional part when done;
  // decreasing priority (order not checked on ties: unstable sort, as dist)
  const auto pibt =
      std::vector<std::pair<std::vector<float>, std::vector<uint> > >({
          // (8 - 5 + 0 + 3) / 3, (8 - 2 + 0 + 2) / 3, (8 - 7 + 0 + 1) / 3
          {{6.f / 3, 8.f / 3, 2.f / 3}, {1, 0, 2}},
          // agents 0 and 2 early: predecessor not fired, release unknown
          {{6.f / 3, 8.f / 3 + 1, 2.f / 3}, {1, 0, 2}},
          // agent 1 registers: (8 - 8 + 2 + 2) / 3, slack 4; agent 0 early,
          // release in 3
          {{6.f / 3, 4.f / 3, 2.f / 3}, {0, 1, 2}},
          {{6.f / 3, 4.f / 3 + 1, 2.f / 3}, {1, 0, 2}},
          // agent 1 done: fractional part
          {{6.f / 3, 1.f / 3, 2.f / 3}, {0, 2, 1}},
          // agents 0 and 2 register: (8 - 8 + 5 + 3) / 3, slack 0, and
          // (8 - 8 + 5 + 1) / 3, slack 2
          {{8.f / 3, 1.f / 3, 6.f / 3}, {0, 2, 1}},
      });

  for (const bool elevate : {false, true}) {  // slack, slack_pibt
    auto K = std::vector<uint>();
    auto W = Windows();
    ASSERT_TRUE(initial_state(ins, K, W));
    auto nodes = std::vector<std::unique_ptr<HNode> >();
    for (uint t = 0; t < steps.size(); ++t) {
      if (t > 0) ASSERT_TRUE(advance_state(ins, steps[t].C, K, W));
      prune_windows(ins, D, steps[t].C, K, W);  // as in the planner
      HNode* parent = t > 0 ? nodes.back().get() : nullptr;
      nodes.emplace_back(new HNode(steps[t].C, K, W, &ins, D, parent, t, 0,
                                   WP_RESET_EACH, &dl, elevate));
      const auto H = nodes.back().get();
      ASSERT_EQ(H->t, t);
      if (elevate) {
        for (uint i = 0; i < ins.N; ++i)
          ASSERT_NEAR(H->priorities[i], pibt[t].first[i], 1e-5)
              << "t=" << t << " i=" << i;
        for (uint r = 1; r < ins.N; ++r)
          ASSERT_GE(H->priorities[H->order[r - 1]], H->priorities[H->order[r]])
              << "t=" << t;
        if (!pibt[t].second.empty())
          ASSERT_EQ(H->order, pibt[t].second) << "t=" << t;
        continue;
      }
      auto slack = H->priorities;
      for (auto& s : slack)
        if (s != DONE) s = -s;
      ASSERT_EQ(slack, steps[t].slack) << "t=" << t;
      ASSERT_EQ(H->order, steps[t].order) << "t=" << t;
    }
    ASSERT_EQ(K, std::vector<uint>({1, 1, 1}));  // all registered at t = 5
  }

  // distance-based at the root: the longest way to go first
  auto K0 = std::vector<uint>();
  auto W0 = Windows();
  initial_state(ins, K0, W0);
  const auto H0 = HNode(ins.starts, K0, W0, &ins, D, nullptr, 0, 0);
  ASSERT_EQ(H0.order, std::vector<uint>({0, 1, 2}));
}

TEST(STN, deadlines)
{
  auto ins = make_ins({xy(0, 0)}, {{xy(7, 0), xy(0, 0)}});

  // unreachable: pruned at the start
  ins.stn = make_stn(ins, "timepoints 1\n0 0\nconstraints 1\n0 1 - 3\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  ASSERT_TRUE(ins.stn->has_deadline);
  auto info = std::string();
  ASSERT_TRUE(solve(ins, info).empty());

  // reachable
  ins.stn = make_stn(ins, "timepoints 1\n0 0\nconstraints 1\n0 1 - 7\n");
  info.clear();
  auto sol = solve(ins, info);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  ASSERT_EQ(replay_events(ins, sol)[0][0], 7);

  // exact time: arrives at 7, registers at 9
  ins.stn = make_stn(ins, "timepoints 1\n0 0\nconstraints 1\n0 1 9 9\n");
  info.clear();
  sol = solve(ins, info, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  ASSERT_EQ(replay_events(ins, sol)[0][0], 9);
  ASSERT_EQ(get_makespan(sol), 16);
}

TEST(STN, load_errors)
{
  auto ins =
      make_ins({xy(0, 0), xy(7, 7)}, {{xy(3, 0), xy(0, 0)}, {xy(7, 5), xy(7, 7)}});
  auto valid = [&](const std::string& text) {
    return make_stn(ins, text)->valid;
  };
  ASSERT_TRUE(valid("# comment\ntimepoints 0\nconstraints 0\n"));
  ASSERT_TRUE(valid("timepoints 2\n0 0  # A\n1 0\nconstraints 1\n1 2 0 -\n"));
  ASSERT_FALSE(valid(""));
  ASSERT_FALSE(valid("timepoints 1\n0 0\nconstraints 1\n0 1 5 3\n"));  // inconsistent
  ASSERT_FALSE(valid("timepoints 2\n0 0\n1 0\nconstraints 1\n1 2 0 4\n"));  // upper bound
  ASSERT_FALSE(valid("timepoints 1\n0 1\nconstraints 0\n"));  // final waypoint
  ASSERT_FALSE(valid("timepoints 1\n2 0\nconstraints 0\n"));  // no agent 2
  ASSERT_FALSE(valid("timepoints 2\n0 0\n0 0\nconstraints 0\n"));  // duplicated
  ASSERT_FALSE(valid("timepoints 1\n0 0\nconstraints 1\n0 2 0 -\n"));  // no tp 2
  ASSERT_FALSE(valid("timepoints 1\n0 0\nconstraints 1\n0 1 x -\n"));
  ASSERT_FALSE(valid("timepoints 1\n0 0\nconstraints 0\n7\n"));  // trailing
  ASSERT_FALSE(
      TemporalNetwork("./assets/not-found.stn", ins).valid);
}

// an STN without constraints changes nothing: same search
TEST(STN, no_constraints_equals_waypoints)
{
  const auto map = "./assets/random-32-32-10.map";
  auto MT = std::mt19937(0);
  auto ins = Instance(map, &MT, 20, 3, true);
  ASSERT_TRUE(ins.is_valid());

  auto run = [&](std::string& info) {
    auto MT_s = std::mt19937(0);
    return solve(ins, info, 0, nullptr, &MT_s);
  };
  auto info1 = std::string(), info2 = std::string();
  const auto s1 = run(info1);
  auto text = std::string("timepoints ") + std::to_string(ins.N * 3) + "\n";
  for (uint i = 0; i < ins.N; ++i)
    for (uint k = 0; k < 3; ++k)
      text += std::to_string(i) + " " + std::to_string(k) + "\n";
  ins.stn = make_stn(ins, text + "constraints 0\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  const auto s2 = run(info2);
  ASSERT_FALSE(s1.empty());
  ASSERT_EQ(get_info(info1, "num_node_gen"), get_info(info2, "num_node_gen"));
  ASSERT_EQ(s1.size(), s2.size());
  for (size_t t = 0; t < s1.size(); ++t)
    ASSERT_TRUE(is_same_config(s1[t], s2[t]));
}

TEST(STN, private_depots)
{
  // agent 1 leaves its depot (1,0); agent 0 must not cross it
  auto ins = make_ins({xy(0, 0), xy(1, 0)},
                      {{xy(2, 0)}, {xy(1, 3), xy(1, 0)}});
  ins.set_private_depots();
  ASSERT_TRUE(ins.is_valid());
  ASSERT_TRUE(ins.forbidden(0, ins.G.U[xy(1, 0)]));
  ASSERT_FALSE(ins.forbidden(1, ins.G.U[xy(1, 0)]));
  auto info = std::string();
  const auto sol =
      solve(ins, info, 0, nullptr, nullptr, Objective::OBJ_MAKESPAN);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  for (auto& C : sol) ASSERT_NE(C[0], ins.G.U[xy(1, 0)]);

  // a waypoint on the depot of another agent
  auto ins2 = make_ins({xy(0, 0), xy(1, 0)},
                       {{xy(1, 0), xy(2, 0)}, {xy(1, 3), xy(1, 0)}});
  ins2.set_private_depots();
  ASSERT_FALSE(ins2.is_valid());
}

// precedences among agents in a chain, random instances
TEST(STN, random_chain)
{
  const auto map = "./assets/random-32-32-10.map";
  for (uint seed = 0; seed < 3; ++seed) {
    auto MT = std::mt19937(seed);
    const uint N = 10, m = 3;
    auto ins = Instance(map, &MT, N, m, true);
    ASSERT_TRUE(ins.is_valid());
    // event (i, k): timepoint 1 + i * m + k
    // (i+1, 0) at least 2 steps after (i, 0); (i, 1) at least 4 after (i, 0)
    auto text = "timepoints " + std::to_string(N * m) + "\n";
    for (uint i = 0; i < N; ++i)
      for (uint k = 0; k < m; ++k)
        text += std::to_string(i) + " " + std::to_string(k) + "\n";
    auto cons = std::vector<std::string>();
    for (uint i = 0; i < N; ++i) {
      const auto e0 = 1 + i * m;
      cons.push_back(std::to_string(e0) + " " + std::to_string(e0 + 1) + " 4 -");
      if (i + 1 < N)
        cons.push_back(std::to_string(e0) + " " + std::to_string(e0 + m) +
                       " 2 -");
    }
    text += "constraints " + std::to_string(cons.size()) + "\n";
    for (auto& c : cons) text += c + "\n";
    ins.stn = make_stn(ins, text);
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;

    for (auto prio : {PRIO_DIST, PRIO_SLACK, PRIO_SLACK_PIBT}) {
      auto info = std::string();
      const auto deadline = Deadline(5000);
      const auto sol = solve(ins, info, 0, &deadline, &MT, OBJ_NONE, 0.001,
                             WP_RESET_EACH, prio);
      ASSERT_FALSE(sol.empty()) << "seed=" << seed << " priority=" << prio;
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));

      auto info_m = std::string();
      const auto deadline_m = Deadline(1000);
      const auto sol_m = solve(ins, info_m, 0, &deadline_m, &MT, OBJ_MAKESPAN,
                               0.001, WP_RESET_EACH, prio);
      ASSERT_TRUE(is_feasible_solution(ins, sol_m, 1));
      auto D = DistTable(ins);
      ASSERT_GE(get_makespan(sol_m), get_makespan_lower_bound(ins, D));
    }
  }
}

// random instance with a chain of precedences, as in random_chain; with
// abs_deadline > 0, the first waypoint of every agent has to be registered by
// that time
static Instance make_random_chain(uint seed, int abs_deadline = 0)
{
  auto MT = std::mt19937(seed);
  const uint N = 10, m = 3;
  auto ins = Instance("./assets/random-32-32-10.map", &MT, N, m, true);
  // event (i, k): timepoint 1 + i * m + k
  auto text = "timepoints " + std::to_string(N * m) + "\n";
  for (uint i = 0; i < N; ++i)
    for (uint k = 0; k < m; ++k)
      text += std::to_string(i) + " " + std::to_string(k) + "\n";
  auto cons = std::vector<std::string>();
  for (uint i = 0; i < N; ++i) {
    const auto e0 = 1 + i * m;
    cons.push_back(std::to_string(e0) + " " + std::to_string(e0 + 1) + " 4 -");
    if (i + 1 < N)
      cons.push_back(std::to_string(e0) + " " + std::to_string(e0 + m) +
                     " 2 -");
    if (abs_deadline > 0)
      cons.push_back("0 " + std::to_string(e0) + " - " +
                     std::to_string(abs_deadline));
  }
  text += "constraints " + std::to_string(cons.size()) + "\n";
  for (auto& c : cons) text += c + "\n";
  ins.stn = make_stn(ins, text);
  return ins;
}

// without absolute deadlines, T - dl from the node is T* - dl of the
// deadlines computed once, in every state along a solution: slack_pibt can
// skip the recomputation
TEST(STN, node_deadlines_without_absolute)
{
  for (uint seed = 0; seed < 3; ++seed) {
    for (const bool with_stn : {true, false}) {
      auto ins = make_random_chain(seed);
      ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
      ASSERT_FALSE(ins.stn->has_deadline);
      if (!with_stn) ins.stn = nullptr;
      auto D = DistTable(ins);
      int T_star = 0;
      for (auto c : get_completion_lower_bounds(ins, D))
        T_star = std::max(T_star, c);
      const auto dl = waypoint_deadlines(ins, D, T_star);

      auto MT = std::mt19937(seed);
      auto info = std::string();
      const auto sol = solve(ins, info, 0, nullptr, &MT, OBJ_NONE, 0.001,
                             WP_RESET_EACH, PRIO_SLACK_PIBT);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));

      auto K = std::vector<uint>();
      auto W = Windows();
      ASSERT_TRUE(initial_state(ins, K, W));
      for (size_t t = 0; t < sol.size(); ++t) {
        if (t > 0) {
          ASSERT_TRUE(advance_state(ins, sol[t], K, W));
        }
        prune_windows(ins, D, sol[t], K, W);  // as in the planner
        const auto nd = node_deadlines(ins, D, sol[t], K, W);
        if (t == 0) {
          ASSERT_EQ(nd.T, T_star);
        }
        for (uint i = 0; i < ins.N; ++i) {
          ASSERT_EQ(nd.T - nd.dl[i], T_star - dl[i][K[i]])
              << "seed=" << seed << " stn=" << with_stn << " t=" << t
              << " i=" << i;
          // without STN: the remaining travel after the next waypoint
          if (!with_stn) {
            ASSERT_EQ(nd.T - nd.dl[i], (int)D.rem[i][K[i]]);
          }
        }
      }
    }
  }
}

// with an absolute deadline: agent 1 slips one step, the makespan estimated
// from the node grows, the absolute deadline of agent 0 does not move, so
// agent 0 gets a higher priority than with the deadlines computed once
TEST(STN, node_deadlines_absolute)
{
  // agent 0: (0,0) -> P (1,0) -> WA (3,0) -> (3,1); WA by time 6
  // agent 1: (7,7) -> (7,0)
  auto ins = make_ins({xy(0, 0), xy(7, 7)},
                      {{xy(1, 0), xy(3, 0), xy(3, 1)}, {xy(7, 0)}});
  ins.stn = make_stn(ins, "timepoints 1\n0 1\nconstraints 1\n0 1 - 6\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  ASSERT_TRUE(ins.stn->has_deadline);
  auto D = DistTable(ins);
  // T* = max(1 + 2 + 1, 7); WA by min(7 - 1, 6), P by 6 - 2
  ASSERT_EQ(get_completion_lower_bounds(ins, D), std::vector<int>({4, 7}));
  const auto dl = waypoint_deadlines(ins, D, 7);
  ASSERT_EQ(dl, std::vector<std::vector<int> >({{4, 6, 7}, {7}}));

  // root: the same as the deadlines computed once
  auto K = std::vector<uint>();
  auto W = Windows();
  ASSERT_TRUE(initial_state(ins, K, W));
  prune_windows(ins, D, ins.starts, K, W);
  auto nd = node_deadlines(ins, D, ins.starts, K, W);
  ASSERT_EQ(nd.T, 7);
  ASSERT_EQ(nd.dl, std::vector<int>({4, 7}));
  const auto H0 = std::make_unique<HNode>(ins.starts, K, W, &ins, D, nullptr, 0,
                                          0, WP_RESET_EACH, &dl, true);
  // (T - dl + t + dist) / N: (7 - 4 + 0 + 1) / 2, (7 - 7 + 0 + 7) / 2
  ASSERT_NEAR(H0->priorities[0], 4.f / 2, 1e-5);
  ASSERT_NEAR(H0->priorities[1], 7.f / 2, 1e-5);

  // t = 1: agent 0 registers P, agent 1 stays (it slips by one)
  const auto C1 = Config({ins.G.U[xy(1, 0)], ins.G.U[xy(7, 7)]});
  ASSERT_TRUE(advance_state(ins, C1, K, W));
  prune_windows(ins, D, C1, K, W);
  ASSERT_EQ(K, std::vector<uint>({1, 0}));
  nd = node_deadlines(ins, D, C1, K, W);
  // relative to t = 1: agent 1 needs 7 more steps; WA by 6 - 1 = 5 < 7 - 1
  ASSERT_EQ(nd.T, 7);
  ASSERT_EQ(nd.dl, std::vector<int>({5, 7}));
  const auto H1 = std::make_unique<HNode>(C1, K, W, &ins, D, H0.get(), 1, 0,
                                          WP_RESET_EACH, &dl, true);
  // agent 0: (7 - 5 + 1 + 2) / 2; with the deadline computed once it would
  // be (7 - 6 + 1 + 2) / 2. Agent 1: +1
  ASSERT_NEAR(H1->priorities[0], 5.f / 2, 1e-5);
  ASSERT_NEAR(H1->priorities[1], 7.f / 2 + 1, 1e-5);
}

// slack_pibt with absolute deadlines (recomputation in the planner): valid
// solutions, as with the other priorities
TEST(STN, slack_pibt_absolute_deadlines)
{
  for (uint seed = 0; seed < 3; ++seed) {
    auto ins0 = make_random_chain(seed);
    auto D0 = DistTable(ins0);
    int T_star = 0;
    for (auto c : get_completion_lower_bounds(ins0, D0))
      T_star = std::max(T_star, c);
    // loose enough to be met, binding when the plan slips a lot
    auto ins = make_random_chain(seed, 2 * T_star);
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    ASSERT_TRUE(ins.stn->has_deadline);
    for (auto obj : {OBJ_NONE, OBJ_MAKESPAN}) {
      auto MT = std::mt19937(seed);
      auto info = std::string();
      const auto deadline = Deadline(obj == OBJ_NONE ? 5000 : 1000);
      const auto sol = solve(ins, info, 0, &deadline, &MT, obj, 0.001,
                             WP_RESET_EACH, PRIO_SLACK_PIBT);
      ASSERT_FALSE(sol.empty()) << "seed=" << seed << " obj=" << obj;
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
    }
  }
}

// dist, reset at a registered waypoint before 'early': drop on the machine,
// then wait there for the pickup (5 steps later). At the drop the priority
// goes back to the fractional part, then it stays (early) until the pickup
TEST(STN, dist_reset_before_early)
{
  const auto X = xy(3, 0);
  auto ins = make_ins({xy(0, 0), xy(7, 7)}, {{X, X, xy(0, 0)}, {xy(7, 6)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  auto U = [&](uint k) { return ins.G.U[k]; };
  // agent 1 reaches its goal at t = 1 and stays
  const auto configs = std::vector<Config>({
      {U(xy(0, 0)), U(xy(7, 7))},
      {U(xy(1, 0)), U(xy(7, 6))},
      {U(xy(2, 0)), U(xy(7, 6))},
      {U(xy(3, 0)), U(xy(7, 6))},  // agent 0 registers the drop
      {U(xy(3, 0)), U(xy(7, 6))},
  });
  // agent 0: (3 + 0 + 3) / 2 at the root, +1 per step, at the drop the
  // fractional part 0 (it used to stay at 3 + 2), then early: unchanged
  const auto expected = std::vector<float>({3, 4, 5, 0, 0});

  auto K = std::vector<uint>();
  auto W = Windows();
  ASSERT_TRUE(initial_state(ins, K, W));
  auto nodes = std::vector<std::unique_ptr<HNode> >();
  for (uint t = 0; t < configs.size(); ++t) {
    if (t > 0) {
      ASSERT_TRUE(advance_state(ins, configs[t], K, W));
    }
    prune_windows(ins, D, configs[t], K, W);  // as in the planner
    HNode* parent = t > 0 ? nodes.back().get() : nullptr;
    nodes.emplace_back(
        new HNode(configs[t], K, W, &ins, D, parent, t, 0, WP_RESET_EACH));
    ASSERT_NEAR(nodes.back()->priorities[0], expected[t], 1e-5) << "t=" << t;
  }
  ASSERT_EQ(K[0], 1u);  // drop registered, pickup pending
}

// --no_early: the same steps as dist_reset_before_early, the waiting agent
// gains +1 per step; the planner still finds valid solutions
TEST(STN, no_early)
{
  const auto X = xy(3, 0);
  auto ins = make_ins({xy(0, 0), xy(7, 7)}, {{X, X, xy(0, 0)}, {xy(7, 6)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  auto U = [&](uint k) { return ins.G.U[k]; };
  const auto configs = std::vector<Config>({
      {U(xy(0, 0)), U(xy(7, 7))},
      {U(xy(1, 0)), U(xy(7, 6))},
      {U(xy(2, 0)), U(xy(7, 6))},
      {U(xy(3, 0)), U(xy(7, 6))},  // agent 0 registers the drop
      {U(xy(3, 0)), U(xy(7, 6))},
      {U(xy(3, 0)), U(xy(7, 6))},
  });
  // agent 0: reset at the drop, then +1 per step although it waits
  const auto expected_early = std::vector<float>({3, 4, 5, 0, 0, 0});
  const auto expected_no_early = std::vector<float>({3, 4, 5, 0, 1, 2});
  for (const bool early_rule : {true, false}) {
    auto K = std::vector<uint>();
    auto W = Windows();
    ASSERT_TRUE(initial_state(ins, K, W));
    auto nodes = std::vector<std::unique_ptr<HNode> >();
    for (uint t = 0; t < configs.size(); ++t) {
      if (t > 0) {
        ASSERT_TRUE(advance_state(ins, configs[t], K, W));
      }
      prune_windows(ins, D, configs[t], K, W);
      HNode* parent = t > 0 ? nodes.back().get() : nullptr;
      nodes.emplace_back(new HNode(configs[t], K, W, &ins, D, parent, t, 0,
                                   WP_RESET_EACH, nullptr, false, early_rule));
      const auto& expected = early_rule ? expected_early : expected_no_early;
      ASSERT_NEAR(nodes.back()->priorities[0], expected[t], 1e-5)
          << "early=" << early_rule << " t=" << t;
    }
  }

  // planner: valid solutions with every priority, 'early=' in the output
  for (auto prio : {PRIO_DIST, PRIO_SLACK_PIBT}) {
    for (auto reset : {WP_RESET_EACH, WP_RESET_FINAL}) {
      for (const bool early_rule : {true, false}) {
        auto info = std::string();
        const auto sol = solve(ins, info, 0, nullptr, nullptr, OBJ_MAKESPAN,
                               0.001, reset, prio, early_rule);
        ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
        ASSERT_EQ(get_makespan(sol), 11);  // optimal, see wait_on_machine
        ASSERT_EQ(get_info(info, "early"), early_rule ? "1" : "0");
        ASSERT_EQ(get_info(info, "wp_priority_reset"),
                  reset == WP_RESET_EACH ? "each" : "final");
      }
    }
  }
}

// h-value with the waits for the events of the other agents: A reaches WA in
// 10 steps then its goal in 4; B reaches WB in 1 then its goal in 6, and
// registers WB at least 3 steps after A registers WA
static Instance make_two_agents_ins()
{
  auto ins = make_ins({xy(0, 0), xy(2, 7)},
                      {{xy(7, 3), xy(7, 7)}, {xy(1, 7), xy(1, 1)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n1 0\nconstraints 1\n1 2 3 -\n");
  return ins;
}

// old h-value: each agent alone (time_to_go)
static uint h_alone(const Instance& ins, DistTable& D, const Objective obj,
                    const Config& C, const std::vector<uint>& K,
                    const Windows& W)
{
  uint cost = 0;
  for (uint i = 0; i < ins.N; ++i) {
    const auto c = time_to_go(ins, D, K, W, i, C[i]);
    cost = obj == OBJ_MAKESPAN ? std::max(cost, c) : cost + c;
  }
  return cost;
}

TEST(STN, h_value_other_agents)
{
  auto ins = make_two_agents_ins();
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  auto D = DistTable(ins);
  auto K = std::vector<uint>();
  auto W = Windows();
  ASSERT_TRUE(initial_state(ins, K, W));
  prune_windows(ins, D, ins.starts, K, W);  // as in the planner

  // A: 10 + 4; B: WB not before 10 + 3, then 6
  const auto fw = earliest_times(ins, D, ins.starts, K, W);
  ASSERT_EQ(fw.completion, std::vector<int>({14, 19}));
  ASSERT_EQ(fw.T, 19);
  auto P_m = Planner(&ins, nullptr, nullptr, 0, OBJ_MAKESPAN);
  ASSERT_EQ(P_m.get_h_value(ins.starts, K, W), 19u);
  ASSERT_EQ(P_m.get_h_value(ins.starts, K, W, &fw), 19u);
  ASSERT_EQ(h_alone(ins, D, OBJ_MAKESPAN, ins.starts, K, W), 14u);  // before
  auto P_s = Planner(&ins, nullptr, nullptr, 0, OBJ_SUM_OF_LOSS);
  ASSERT_EQ(P_s.get_h_value(ins.starts, K, W), 14u + 19u);
  ASSERT_EQ(h_alone(ins, D, OBJ_SUM_OF_LOSS, ins.starts, K, W), 14u + 7u);
  auto P_n = Planner(&ins, nullptr, nullptr, 0, OBJ_NONE);
  ASSERT_EQ(P_n.get_h_value(ins.starts, K, W), 0u);

  // the bound is tight
  auto info = std::string();
  const auto sol = solve(ins, info, 0, nullptr, nullptr, OBJ_MAKESPAN);
  ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
  ASSERT_EQ(get_makespan(sol), 19);
  ASSERT_EQ(get_info(info, "optimal"), "1");
}

// in every state along the solutions found: the h-value is at least the one
// of each agent alone, and at most the cost that remains along the solution
// (it bounds every solution through that state)
TEST(STN, h_value_lower_bound)
{
  // built one at a time: Instance owns its graph and cannot be copied
  auto make = std::vector<std::function<Instance()> >(
      {make_two_agents_ins, make_chain_ins});
  for (uint seed = 0; seed < 3; ++seed) {
    make.push_back([seed] { return make_random_chain(seed); });
    make.push_back([seed] { return make_random_chain(seed, 200); });
  }
  for (size_t n = 0; n < make.size(); ++n) {
    const auto ins = make[n]();
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    auto D = DistTable(ins);
    for (auto obj : {OBJ_MAKESPAN, OBJ_SUM_OF_LOSS}) {
      auto MT = std::mt19937(n);
      auto info = std::string();
      const auto deadline = Deadline(1000);
      const auto sol = solve(ins, info, 0, &deadline, &MT, obj);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1)) << "n=" << n;
      auto planner = [&](HValue hv) {
        return std::make_unique<Planner>(&ins, nullptr, nullptr, 0, obj, 0.001,
                                         WP_RESET_EACH, PRIO_DIST, true, hv);
      };
      const auto P = planner(H_JOINT);
      const auto P_agent = planner(H_AGENT);
      const auto P_naive = planner(H_NAIVE);

      // states along the solution, and the cost of each step
      auto Ks = std::vector<std::vector<uint> >();
      auto Ws = std::vector<Windows>();
      auto step_cost = std::vector<uint>();
      auto K = std::vector<uint>();
      auto W = Windows();
      ASSERT_TRUE(initial_state(ins, K, W));
      for (size_t t = 0; t < sol.size(); ++t) {
        if (t > 0) {
          uint c = 0;
          for (uint i = 0; i < ins.N; ++i) {
            const auto g = ins.goals[i];
            if (!ins.intermediates_done(K, i) || sol[t - 1][i] != g ||
                sol[t][i] != g)
              ++c;
          }
          step_cost.push_back(obj == OBJ_MAKESPAN ? 1 : c);
          ASSERT_TRUE(advance_state(ins, sol[t], K, W));
        }
        prune_windows(ins, D, sol[t], K, W);  // as in the planner
        Ks.push_back(K);
        Ws.push_back(W);
      }
      uint remaining = 0;
      for (int t = (int)sol.size() - 1; t >= 0; --t) {
        if (t + 1 < (int)sol.size()) remaining += step_cost[t];
        // naive <= agent <= joint <= remaining
        const auto h = P->get_h_value(sol[t], Ks[t], Ws[t]);
        const auto h_agent = P_agent->get_h_value(sol[t], Ks[t], Ws[t]);
        const auto h_naive = P_naive->get_h_value(sol[t], Ks[t], Ws[t]);
        ASSERT_LE(h, remaining) << "n=" << n << " obj=" << obj << " t=" << t;
        ASSERT_EQ(h_agent, h_alone(ins, D, obj, sol[t], Ks[t], Ws[t]));
        ASSERT_GE(h, h_agent) << "n=" << n << " obj=" << obj << " t=" << t;
        ASSERT_GE(h_agent, h_naive)
            << "n=" << n << " obj=" << obj << " t=" << t;
      }
    }
  }
}

// --h_value: the three lower bounds, and the same optimum with each
TEST(STN, h_value_variants)
{
  // value at the start: {naive, agent, joint} for makespan and sum of loss
  struct Case {
    std::function<Instance()> make;
    std::vector<uint> makespan, sum_of_loss;
    int optimum;  // makespan
  };
  const auto X = xy(3, 0);
  const auto cases = std::vector<Case>({
      // drop and pickup 5 apart: its own wait, 3 + 0 + 3 without it
      {[X] {
         auto ins = make_ins({xy(0, 0)}, {{X, X, xy(0, 0)}});
         ins.stn =
             make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 5 -\n");
         return ins;
       },
       {6, 11, 11},
       {6, 11, 11},
       11},
      // B waits for A: only joint sees it
      {make_two_agents_ins, {14, 14, 19}, {21, 21, 33}, 19},
  });
  for (size_t n = 0; n < cases.size(); ++n) {
    const auto ins = cases[n].make();
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    auto D = DistTable(ins);
    auto K = std::vector<uint>();
    auto W = Windows();
    ASSERT_TRUE(initial_state(ins, K, W));
    prune_windows(ins, D, ins.starts, K, W);
    for (auto obj : {OBJ_MAKESPAN, OBJ_SUM_OF_LOSS}) {
      const auto& expected =
          obj == OBJ_MAKESPAN ? cases[n].makespan : cases[n].sum_of_loss;
      for (auto hv : {H_NAIVE, H_AGENT, H_JOINT}) {
        auto P = Planner(&ins, nullptr, nullptr, 0, obj, 0.001, WP_RESET_EACH,
                         PRIO_DIST, true, hv);
        ASSERT_EQ(P.get_h_value(ins.starts, K, W), expected[hv])
            << "n=" << n << " obj=" << obj << " h=" << hv;
      }
    }
    // all lower bounds: the same optimum; 'h_value=' in the output
    for (auto hv : {H_NAIVE, H_AGENT, H_JOINT}) {
      auto info = std::string();
      const auto sol = solve(ins, info, 0, nullptr, nullptr, OBJ_MAKESPAN,
                             0.001, WP_RESET_EACH, PRIO_SLACK_PIBT, true, hv);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
      ASSERT_EQ(get_makespan(sol), cases[n].optimum) << "n=" << n;
      ASSERT_EQ(get_info(info, "optimal"), "1");
      std::ostringstream name;
      name << hv;
      ASSERT_EQ(get_info(info, "h_value"), name.str());
    }
  }
}

// A reaches WA in 10 steps; B reaches WB1 in 1, then WB2 in 6 more, and
// registers WB1 at least 1 step after A registers WA, WB2 by time 'dl'.
// The STN alone propagates the deadline to WA (by dl - 1) and to WB1, but not
// B's travel between WB1 and WB2: each agent alone can meet its deadlines,
// together B registers WB2 at 10 + 1 + 6 = 17 at the earliest
static Instance make_deadline_ins(int dl)
{
  auto ins = make_ins({xy(0, 0), xy(2, 7)},
                      {{xy(7, 3), xy(7, 7)}, {xy(1, 7), xy(1, 1), xy(2, 1)}});
  ins.stn = make_stn(ins,
                     "timepoints 3\n0 0\n1 0\n1 1\nconstraints 2\n"
                     "1 2 1 -\n0 3 - " +
                         std::to_string(dl) + "\n");
  return ins;
}

TEST(STN, deadline_check)
{
  auto planner = [](const Instance& ins, DeadlineCheck dc) {
    return std::make_unique<Planner>(&ins, nullptr, nullptr, 0, OBJ_NONE, 0.001,
                                     WP_RESET_EACH, PRIO_DIST, true, H_JOINT,
                                     true, dc);
  };

  // deadline 14: no solution, only joint sees it at the start
  {
    const auto ins = make_deadline_ins(14);
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    ASSERT_TRUE(ins.stn->has_deadline);
    auto D = DistTable(ins);
    auto K = std::vector<uint>();
    auto W = Windows();
    ASSERT_TRUE(initial_state(ins, K, W));
    prune_windows(ins, D, ins.starts, K, W);
    ASSERT_TRUE(planner(ins, DL_NONE)->meets_deadlines(ins.starts, K, W));
    ASSERT_TRUE(planner(ins, DL_AGENT)->meets_deadlines(ins.starts, K, W));
    ASSERT_FALSE(planner(ins, DL_JOINT)->meets_deadlines(ins.starts, K, W));
    ASSERT_TRUE(earliest_times(ins, D, ins.starts, K, W).dead);

    for (auto dc : {DL_AGENT, DL_JOINT}) {
      auto info = std::string();
      const auto sol = solve(ins, info, 0, nullptr, nullptr, OBJ_NONE, 0.001,
                             WP_RESET_EACH, PRIO_DIST, true, H_JOINT, true, dc);
      ASSERT_TRUE(sol.empty());
      ASSERT_EQ(get_info(info, "stopped"), "complete");  // proven
      if (dc == DL_JOINT) {
        ASSERT_EQ(get_info(info, "loop_cnt"), "0");  // at the start
      }
    }
  }

  // deadline 17: met exactly; the same optimum with every check, and every
  // state along it passes the joint check (it never discards a state with a
  // solution)
  {
    const auto ins = make_deadline_ins(17);
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    auto D = DistTable(ins);
    for (auto dc : {DL_NONE, DL_AGENT, DL_JOINT}) {
      auto info = std::string();
      const auto sol =
          solve(ins, info, 0, nullptr, nullptr, OBJ_MAKESPAN, 0.001,
                WP_RESET_EACH, PRIO_SLACK_PIBT, true, H_JOINT, true, dc);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
      ASSERT_EQ(get_makespan(sol), 18);  // B: 17 + 1
      ASSERT_EQ(get_info(info, "optimal"), "1");
      std::ostringstream name;
      name << dc;
      ASSERT_EQ(get_info(info, "deadline_check"), name.str());

      const auto P = planner(ins, DL_JOINT);
      auto K = std::vector<uint>();
      auto W = Windows();
      ASSERT_TRUE(initial_state(ins, K, W));
      for (size_t t = 0; t < sol.size(); ++t) {
        if (t > 0) {
          ASSERT_TRUE(advance_state(ins, sol[t], K, W));
        }
        prune_windows(ins, D, sol[t], K, W);
        ASSERT_TRUE(P->meets_deadlines(sol[t], K, W)) << "t=" << t;
      }
    }
  }
}

// --no_prune_windows: the same optimum, 'prune_windows=' in the output
TEST(STN, no_prune_windows)
{
  auto make = std::vector<std::function<Instance()> >(
      {make_chain_ins, make_two_agents_ins,
       [] { return make_deadline_ins(17); }});
  const auto optimum = std::vector<int>({8, 19, 18});
  for (size_t n = 0; n < make.size(); ++n) {
    const auto ins = make[n]();
    ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
    for (const bool prune : {true, false}) {
      auto info = std::string();
      const auto sol =
          solve(ins, info, 0, nullptr, nullptr, OBJ_MAKESPAN, 0.001,
                WP_RESET_EACH, PRIO_SLACK_PIBT, true, H_JOINT, prune);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1));
      ASSERT_EQ(get_makespan(sol), optimum[n]) << "n=" << n;
      ASSERT_EQ(get_info(info, "optimal"), "1");
      ASSERT_EQ(get_info(info, "prune_windows"), prune ? "1" : "0");
    }
  }
}

// reference: the previous earliest_times and node_deadlines, fixed-point
// iterations over the dense minimal network (all pairs of pending events)
static uint dense_rounds(const Instance& ins)
{
  uint rounds = (ins.stn != nullptr ? ins.stn->E : 0) + 1;
  for (uint i = 0; i < ins.N; ++i) rounds += ins.m(i);
  return rounds;
}

static EarliestTimes earliest_times_dense(const Instance& ins, DistTable& D,
                                          const Config& C,
                                          const std::vector<uint>& K,
                                          const Windows& W)
{
  const auto S = ins.stn.get();  // nullptr: travel times only
  const long long INF = TemporalNetwork::INF;
  const uint E = S != nullptr ? S->E : 0;
  auto event = [&](uint i, uint k) {
    return (S != nullptr && k + 1 < ins.m(i)) ? S->event_of[i][k] : -1;
  };
  auto pending = [&](uint x) { return K[S->agent[x]] <= S->index[x]; };

  // earliest firing time of each pending event, from its window, raised until
  // a fixed point (see get_completion_lower_bounds), and earliest completion
  thread_local std::vector<long long> est;
  est.assign(E, 0);
  for (auto& w : W) est[w.e] = w.lo;
  auto res = EarliestTimes{0, std::vector<int>(ins.N, 0), false};
  bool changed = true;
  for (uint r = dense_rounds(ins); changed && r-- > 0;) {
    changed = false;
    for (uint i = 0; i < ins.N; ++i) {
      long long tau = 0;
      auto pos = C[i];
      for (uint k = K[i]; k < ins.m(i); ++k) {
        tau += D.get_wp(i, k, pos);  // arrival at waypoint k
        pos = ins.waypoints[i][k];
        const int e = event(i, k);
        if (e <= 0) continue;
        // t_e >= t_x - D[e][x] for every pending event x
        for (uint x = 1; x < E; ++x) {
          if ((int)x != e && pending(x) && S->D[e][x] < INF)
            tau = std::max(tau, est[x] - S->D[e][x]);
        }
        tau = std::max(tau, est[e]);
        if (tau > est[e]) {
          est[e] = tau;
          changed = true;
        }
      }
      res.completion[i] = (int)tau;
    }
  }
  for (auto c : res.completion) res.T = std::max(res.T, c);
  for (auto& w : W)
    if (w.hi < TemporalNetwork::INF && est[w.e] > w.hi) res.dead = true;
  return res;
}

static NodeDeadlines node_deadlines_dense(const Instance& ins, DistTable& D,
                                          const Config& C,
                                          const std::vector<uint>& K,
                                          const Windows& W,
                                          const EarliestTimes* fw)
{
  const auto S = ins.stn.get();  // nullptr: travel times only
  const long long INF = TemporalNetwork::INF;
  const uint E = S != nullptr ? S->E : 0;
  auto event = [&](uint i, uint k) {
    return (S != nullptr && k + 1 < ins.m(i)) ? S->event_of[i][k] : -1;
  };
  auto pending = [&](uint x) { return K[S->agent[x]] <= S->index[x]; };
  const long long T =
      fw != nullptr ? fw->T : earliest_times_dense(ins, D, C, K, W).T;
  // deadlines of the pending events, relative to now
  auto hi = std::vector<long long>(E, INF);
  for (auto& w : W) hi[w.e] = w.hi;
  const uint rounds = dense_rounds(ins);

  // backward from T: latest firing time of each pending event (see
  // waypoint_deadlines), with the deadlines in W instead of those from the
  // origin
  auto lst = std::vector<long long>(E, INF);
  for (uint x = 1; x < E; ++x)
    if (pending(x)) lst[x] = std::min(T, hi[x]);
  auto dl = std::vector<int>(ins.N, (int)T);
  bool changed = true;
  for (uint r = rounds; changed && r-- > 0;) {
    changed = false;
    // (a) travel times, backward along each remaining sequence
    for (uint i = 0; i < ins.N; ++i) {
      long long d = T;  // final waypoint
      for (int k = (int)ins.m(i) - 2; k >= (int)K[i]; --k) {
        d -= D.get_wp(i, k + 1, ins.waypoints[i][k]);
        const int e = event(i, k);
        if (e > 0) {
          if (d < lst[e]) {
            lst[e] = d;
            changed = true;
          }
          d = lst[e];
        }
      }
      dl[i] = (int)d;
    }
    // (b) STN, between pending events
    for (uint a = 1; a < E; ++a) {
      if (!pending(a)) continue;
      for (uint b = 1; b < E; ++b) {
        if (a == b || !pending(b) || S->D[a][b] >= INF) continue;
        if (lst[a] + S->D[a][b] < lst[b]) {
          lst[b] = lst[a] + S->D[a][b];
          changed = true;
        }
      }
    }
  }
  return {(int)T, dl};
}

// random precedences between the events of different agents, compatible
// with the sequences (edges only forward in a random interleaving of them),
// lower bounds 0..4, some delays within a sequence; with abs_deadline > 0,
// also a deadline on every third event
static Instance make_random_dag(uint seed, int abs_deadline = 0)
{
  auto MT = std::mt19937(seed);
  const uint N = 8, m = 3;
  auto ins = Instance("./assets/random-32-32-10.map", &MT, N, m, true);
  // event (i, k): timepoint 1 + i * m + k
  auto inter = std::vector<uint>();  // timepoints, interleaving the sequences
  auto next = std::vector<uint>(N, 0);
  while (inter.size() < N * m) {
    const auto i = get_random_int(&MT, 0, N - 1);
    if (next[i] < m) inter.push_back(1 + i * m + next[i]++);
  }
  auto cons = std::vector<std::string>();
  for (uint a = 0; a < inter.size(); ++a)
    for (uint b = a + 1; b < inter.size(); ++b) {
      const bool same = (inter[a] - 1) / m == (inter[b] - 1) / m;
      if (get_random_float(&MT) < (same ? 0.3 : 0.08))
        cons.push_back(std::to_string(inter[a]) + " " +
                       std::to_string(inter[b]) + " " +
                       std::to_string(get_random_int(&MT, 0, 4)) + " -");
    }
  if (abs_deadline > 0)
    for (uint t = 1; t <= N * m; t += 3)
      cons.push_back("0 " + std::to_string(t) + " - " +
                     std::to_string(abs_deadline));
  auto text = "timepoints " + std::to_string(N * m) + "\n";
  for (uint i = 0; i < N; ++i)
    for (uint k = 0; k < m; ++k)
      text += std::to_string(i) + " " + std::to_string(k) + "\n";
  text += "constraints " + std::to_string(cons.size()) + "\n";
  for (auto& c : cons) text += c + "\n";
  ins.stn = make_stn(ins, text);
  return ins;
}

// direct precedences in topological order (one pass) give the same earliest
// times, completion times, makespan, deadlines and dead flag as the fixed
// point over the dense minimal network, in every state along the solutions
TEST(STN, topological_equals_dense)
{
  auto make = std::vector<std::function<Instance()> >(
      {make_chain_ins, make_two_agents_ins,
       [] { return make_deadline_ins(17); },
       // simultaneous drop and pickup (the same cell): not one pass
       [] {
         const auto X = xy(3, 0);
         auto ins = make_ins({xy(0, 0), xy(7, 7)},
                             {{X, X, xy(0, 0)}, {xy(5, 0), xy(7, 0)}});
         ins.stn = make_stn(ins,
                            "timepoints 3\n0 0\n0 1\n1 0\nconstraints 2\n"
                            "1 2 0 0\n3 1 2 -\n");
         return ins;
       }});
  for (uint seed = 0; seed < 4; ++seed) {
    make.push_back([seed] { return make_random_chain(seed); });
    make.push_back([seed] { return make_random_chain(seed, 200); });
    make.push_back([seed] { return make_random_dag(seed); });
    make.push_back([seed] { return make_random_dag(seed, 300); });
  }
  uint states = 0, not_exact = 0;
  for (size_t n = 0; n < make.size(); ++n) {
    const auto ins = make[n]();
    ASSERT_TRUE(ins.stn->valid) << "n=" << n << " " << ins.stn->error;
    if (!ins.stn->order_exact) ++not_exact;
    auto D = DistTable(ins);
    for (auto prio : {PRIO_DIST, PRIO_SLACK_PIBT}) {
      auto MT = std::mt19937(n);
      auto info = std::string();
      const auto deadline = Deadline(3000);
      const auto sol = solve(ins, info, 0, &deadline, &MT, OBJ_NONE, 0.001,
                             WP_RESET_EACH, prio);
      ASSERT_TRUE(is_feasible_solution(ins, sol, 1)) << "n=" << n;
      auto K = std::vector<uint>();
      auto W = Windows();
      ASSERT_TRUE(initial_state(ins, K, W));
      for (size_t t = 0; t < sol.size(); ++t) {
        if (t > 0) {
          ASSERT_TRUE(advance_state(ins, sol[t], K, W));
        }
        prune_windows(ins, D, sol[t], K, W);
        const auto a = earliest_times(ins, D, sol[t], K, W);
        const auto b = earliest_times_dense(ins, D, sol[t], K, W);
        ASSERT_EQ(a.completion, b.completion) << "n=" << n << " t=" << t;
        ASSERT_EQ(a.T, b.T);
        ASSERT_EQ(a.dead, b.dead);
        ASSERT_FALSE(a.dead);  // along a solution
        const auto c = node_deadlines(ins, D, sol[t], K, W);
        const auto d = node_deadlines_dense(ins, D, sol[t], K, W, nullptr);
        ASSERT_EQ(c.T, d.T);
        ASSERT_EQ(c.dl, d.dl) << "n=" << n << " t=" << t;
        ++states;
      }
    }
  }
  ASSERT_GT(states, 1000u);
  ASSERT_EQ(not_exact, 1u);  // the simultaneous events

  // a dead state: the same flag
  const auto ins = make_deadline_ins(14);
  auto D = DistTable(ins);
  auto K = std::vector<uint>();
  auto W = Windows();
  ASSERT_TRUE(initial_state(ins, K, W));
  prune_windows(ins, D, ins.starts, K, W);
  ASSERT_TRUE(earliest_times(ins, D, ins.starts, K, W).dead);
  ASSERT_TRUE(earliest_times_dense(ins, D, ins.starts, K, W).dead);
}

// simultaneous events of an agent on different cells: the STN alone is
// consistent, with the travel time between them it is not; the passes over
// the events stop (no infinite loop) and the state is dead
TEST(STN, simultaneous_different_cells)
{
  auto ins = make_ins({xy(0, 0)}, {{xy(3, 0), xy(5, 0), xy(0, 0)}});
  ins.stn = make_stn(ins, "timepoints 2\n0 0\n0 1\nconstraints 1\n1 2 0 0\n");
  ASSERT_TRUE(ins.stn->valid) << ins.stn->error;
  ASSERT_FALSE(ins.stn->order_exact);
  auto D = DistTable(ins);
  auto K = std::vector<uint>();
  auto W = Windows();
  ASSERT_TRUE(initial_state(ins, K, W));
  prune_windows(ins, D, ins.starts, K, W);
  ASSERT_TRUE(earliest_times(ins, D, ins.starts, K, W).dead);
  node_deadlines(ins, D, ins.starts, K, W);  // terminates

  // no solution, with every check and objective (the joint check at once)
  for (auto dc : {DL_NONE, DL_AGENT, DL_JOINT}) {
    for (auto obj : {OBJ_NONE, OBJ_MAKESPAN}) {
      auto info = std::string();
      const auto deadline = Deadline(3000);
      const auto sol =
          solve(ins, info, 0, &deadline, nullptr, obj, 0.001, WP_RESET_EACH,
                PRIO_SLACK_PIBT, true, H_JOINT, true, dc);
      ASSERT_TRUE(sol.empty());
    }
  }
}
