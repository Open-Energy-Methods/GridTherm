# v0.6.1 — AC-feasible electrothermal dispatch on a synthetic benchmark

## Scope

Uses the same 36 synthetic 72-hour weather/outage scenarios and circuit as
v0.6.0. All impedances, loads, equipment constraints and heating-factor bounds
are synthetic. The proposed LP is an inner restriction of the specified
balanced constant-PQ AC model, not an exact nonlinear OPF or global optimum.
No real transformer rating or failure probability is established. The optimiser
uses perfect 24-hour input knowledge and carries its own planning thermal
states between days, not the hidden realised heating factors. No export or
island operation is allowed. Fixed net-load PF=.95 is retained to enable a
like-for-like electrical model comparison; independent inverter reactive-power
and apparent-power constraints are not included. Disconnected buses serve no
load, and their batteries neither charge nor discharge. Slack losses are supplied
by an ideal unlimited slack source; there is no independent upstream power cap.

## Sufficient AC restriction

For each topology, reduce the admittance matrix to the slack-connected PQ
buses. Let Z=Y_LL^-1, H be the branch current transfer matrix, and p>=0 be
net bus active demand in MW. With c=(1-j tan(arccos(PF)))/Sbase, the fixed-point
map is v=1-Z diag(c p) / conjugate(v), where division is elementwise. More
explicitly this is v=1-Z[(c p)/conjugate(v)]. Define A=|Z diag(c)|, D=Re(Z diag(c)).
For radius r, impose A p <= r(1-r) rowwise. On the closed complex infinity-norm
ball |v_i-1|<=r, this maps the ball into itself and has Lipschitz constant <=
r/(1-r)<1. Banach's theorem guarantees a unique solution within the ball,
not global uniqueness of all AC solutions. The difference from v_lin=1-Z(c p)
is bounded componentwise by A p*r/(1-r). Enforce

    (D + A*r/(1-r)) p <= 1 - Vmin

which ensures Re(v)>=Vmin and hence |v|>=Vmin. The upper voltage bound follows
from Dp>=0, |Z(c p)|<=r(1-r), and the triangle inequality:

    |v| <= sqrt(1+[r(1-r)]^2)+r^2 <= Vmax.

The code checks these prerequisites; radius values .08, .10, .12 are tested.
For transformer branch currents use |I|<= |H diag(c)|p/Vmin. For the tie,
with both transformers in service, bound the nominal complex current by its
rotated real/imaginary L1 norm plus |H_tie diag(c)|p*r/Vmin. Four linear
inequalities enforce this bound. With one supply use the simpler triangle
bound. Both are valid; the screen evaluates the smaller of the two. These
bounds constrain actual physical branch currents, not arbitrary independent
transport flows. All disconnected load-bus injections are forced to zero.

Reference background: Bolognani and Zampieri, On the Existence and Linear
Approximation of the Power Flow Solution in Power Distribution Networks,
IEEE Trans. Power Systems, DOI 10.1109/TPWRS.2015.2395452 (arXiv:1403.5031).
The specific restriction above is a derived sufficient bound for this benchmark,
not a reproduction of that paper's numerical results.

## Thermal restriction

The convex oil and winding heating curves are overbounded by piecewise-linear
secants over [0,1.3] p.u. current. The robust policies multiply the oil and
winding heating contributions by 1.08 and 1.10 respectively. With fixed time
constants, nonnegative heating factors and positive exact state transition,
this gives a componentwise upper thermal trajectory from the common initial
state. For each 15-minute interval the two states individually evolve
monotonically under constant inputs; all four endpoint combinations bound
their sum throughout the interval. Hourly oil states are bounded at endpoints.
No temperature slack is permitted. These are conditional sufficient guarantees
for the assumed model, not measured uncertainty intervals or field limits.

## Results (36 scenarios each)

| Policy | Mean ENS MWh/72h | Electrical violation hours | Thermal violation hours |
|---|---:|---:|---:|
| Static | 95.3618 | 0 | 0 |
| Static + flex | 46.9005 | 0 | 0 |
| Thermal only | 70.7646 | 0 | 0 |
| Nominal thermal + flex | 37.7838 | 0 | 107 |
| Robust thermal + flex (r=.10) | 40.5690 | 0 | 0 |
| Robust thermal + flex (r=.08) | 43.2251 | 0 | 0 |
| Robust thermal + flex (r=.12) | 41.3421 | 0 | 0 |

ENS includes unserved inflexible energy and uncompleted flexible tasks. The
robust AC policy reduces ENS by 13.50% relative to the matched AC static+flex
baseline and by 57.46% relative to static without flex (combined effect).
Against the previous transport envelope the new policy adds 6.2348 MWh
mean ENS (18.16%); 27 cases increase and nine tie at 1e-6 MWh tolerance.
The difference combines physical constraints, conservative restriction,
propagation of the planning state, and no island service. It is not a pure
estimate of the price of exact AC feasibility. The radius sweep is sensitivity
analysis, not a convergence or optimal-radius proof. Nominal heating is not a
qualified robust dispatch policy, notwithstanding its electrical feasibility.

## Verification

* Nonlinear power-flow replay: 18,144 hours, all converged, no electrical
  violations. Maximum equation residual 1.353e-10 p.u., loss balance error
  3.426e-11 MW. SOC residual up to 1.462e-6 MWh (LP numerical tolerance), task
  energy residual 3.327e-7 MWh, terminal SOC error zero. No simultaneous charge/
  discharge or island service. Min connected voltage .955092675 p.u.
* Independent fixed-point iteration vs previous nonlinear root solver:
  2,400 synthetic points spanning eight topology combinations, three radii,
  and interior/boundary points. No constraint or bound violations. Maximum
  root-current difference 1.233e-10 p.u., root-voltage difference 2.823e-12 p.u.
  Both algorithms share the same synthetic circuit specifications; this is not
  external software or real-device validation.
* Thermal corner replay: 216 robust policy/scenario schedules, simultaneous
  upper oil and winding factors. Zero violations; max hot spot 108.23495 C,
  max oil 91.90153 C. Initial states, thermal constants, ambient, electrical
  inputs and topology assumed exact. No guarantee for other uncertainty types.
* 107 automated tests pass. All earlier data and code retained; README and
  pyproject version updated. Prior v060 manifest verified before modifications.
* Full replay initially exceeded runtime limit; restarted and saved all 36
  checkpoints in batches. Aggregated results use only completed checkpoints.
  Direct upstream pandapower and Alliander comparison not executed.

## Next gate

Compare to independent pandapower, then investigate less conservative
nonlinear AC-constrained optimisation, reactive-power/inverter limits,
rolling forecast-driven dispatch, and a standard CIGRE MV benchmark. Islanded
service requires separate grid-forming and protection assumptions. New SINTEF
experimental data/configurations remain necessary for independent asset-level
qualification. No GitHub publication was performed.
