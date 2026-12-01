#include "../include/lacam2.hpp"

Solution solve(const Instance& ins, std::string& additional_info,
               const int verbose, const Deadline* deadline, std::mt19937* MT,
               const Objective objective, const float restart_rate,
               const PriorityReset wp_reset, const PriorityMode priority,
               const bool early_rule, const HValue h_value,
               const bool prune_windows, const DeadlineCheck deadline_check)
{
  auto planner =
      Planner(&ins, deadline, MT, verbose, objective, restart_rate, wp_reset,
              priority, early_rule, h_value, prune_windows, deadline_check);
  return planner.solve(additional_info);
}
