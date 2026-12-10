"""Depths for SFR reaches with n-point cross-sections, across the cases that
exercise the rating table used to start the depth calculation.

For a reach with an n-point cross-section, SFR solves Manning's equation for
depth by Newton-Raphson, starting from a depth interpolated from a table of
unit discharge built for each reach. The table only supplies the starting
depth, so the depth found must still satisfy Manning's equation. This test
checks that in the cases where the table matters:

* reaches with different n-point cross-sections in one package (each reach
  must use its own table), next to a reach with no cross-section (no table);
* flows from small to larger than the top of the table. Started from a dry
  reach, the largest flow on the "natural" section takes a first step to a
  depth so large that the depth perturbation is lost to round-off, and the
  iteration stops there (a depth of about 8e11 instead of 171). Flows above
  the table are started from the top of the table;
* Manning's roughness changed in a stress period (roughness is applied when
  the table is used, not when it is built);
* a cross-section replaced in a stress period (the table must be rebuilt).

Expected depths are calculated with the Python implementation in
cross_section_functions.py.
"""

import os

import flopy
import numpy as np
import pytest
from cross_section_functions import get_depths
from framework import TestFramework

cases = ["sfr-xs-rating"]

nlay, nrow, ncol = 1, 1, 1
top = 0.0
botm = -10.0
strt = 0.0

rlen = 50.0
rwid = 10.0
rough = 0.03
slope = 0.001
rbth = 1.0
rhk = 0.0
ustrf = 1.0
ndv = 0


def _natural_section(npts=16):
    """Deterministic irregular section, like one cut from a terrain model."""
    x = np.linspace(0.0, 1.0, npts)
    h = 2.5 * (2.0 * x - 1.0) ** 2 + 0.15 * np.cos(7.0 * np.pi * x)
    return x, h - h.min(), np.ones(npts)


# cross-sections as station fraction, height and Manning's fraction.
# None is a reach without a cross-section (rectangular, width rwid).
sections = {
    "rectangular": None,
    "trapezoid": (
        np.array([0.0, 0.3, 0.7, 1.0]),
        np.array([2.0, 0.0, 0.0, 2.0]),
        np.ones(4),
    ),
    "compound": (
        np.array([0.0, 0.05, 0.3, 0.4, 0.45, 0.55, 0.6, 0.7, 0.95, 1.0]),
        np.array([3.0, 2.0, 1.9, 1.5, 0.0, 0.0, 1.5, 1.9, 2.0, 3.0]),
        np.array([2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]),
    ),
    "natural": _natural_section(),
    "shallow": (
        np.array([0.0, 0.1, 0.9, 1.0]),
        np.array([0.05, 0.0, 0.0, 0.05]),
        np.ones(4),
    ),
}
reach_sections = list(sections.keys())
nreaches = len(reach_sections)

# section that replaces the "natural" section in the last stress period
replacement_reach = reach_sections.index("natural")
replacement_section = (
    np.array([0.0, 0.5, 1.0]),
    np.array([4.0, 0.0, 4.0]),
    np.ones(3),
)

# inflow and roughness for each stress period. The largest flow gives
# depths above the top of every rating table (100 for these sections).
inflows = [1.0e-3, 0.1, 1.0, 10.0, 100.0, 1000.0, 5.0e4, 10.0, 10.0]
roughs = [rough] * 7 + [2.0 * rough] * 2
nper = len(inflows)
iper_manning = 7
iper_replace = 8


def section_for(irch, iper):
    if irch == replacement_reach and iper >= iper_replace:
        return replacement_section
    return sections[reach_sections[irch]]


def build_models(idx, test):
    name = cases[idx]
    sim = flopy.mf6.MFSimulation(
        sim_name=name, version="mf6", exe_name="mf6", sim_ws=test.workspace
    )
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=[(1.0, 1, 1.0)] * nper)
    flopy.mf6.ModflowIms(sim, print_option="SUMMARY", complexity="simple")
    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=nlay, nrow=nrow, ncol=ncol, delr=100.0, delc=100.0, top=top, botm=botm
    )
    flopy.mf6.ModflowGwfnpf(gwf)
    flopy.mf6.ModflowGwfic(gwf, strt=strt)
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=[[(0, 0, 0), strt]])

    packagedata = []
    connectiondata = []
    for irch in range(nreaches):
        ncon = 1 if irch in (0, nreaches - 1) else 2
        packagedata.append(
            [irch, "none", rlen, rwid, slope, top, rbth, rhk, rough, ncon, ustrf, ndv]
        )
        conn = [irch]
        if irch > 0:
            conn.append(irch - 1)
        if irch < nreaches - 1:
            conn.append(-(irch + 1))
        connectiondata.append(conn)

    # cross-section tables
    tables = {}
    for irch, key in enumerate(reach_sections):
        if sections[key] is not None:
            tables[irch] = (f"{name}.{key}.tab", sections[key])
    replacement_tab = f"{name}.replacement.tab"
    crosssections = [[irch, fname] for irch, (fname, _) in tables.items()]

    perioddata = {}
    for iper in range(nper):
        spd = [[0, "inflow", inflows[iper]]]
        if iper == iper_manning:
            spd += [[irch, "manning", roughs[iper]] for irch in range(nreaches)]
        if iper == iper_replace:
            spd.append([replacement_reach, "cross_section", replacement_tab])
        perioddata[iper] = spd

    sfr = flopy.mf6.ModflowGwfsfr(
        gwf,
        print_stage=True,
        print_flows=True,
        print_input=True,
        nreaches=nreaches,
        packagedata=packagedata,
        crosssections=crosssections,
        connectiondata=connectiondata,
        perioddata=perioddata,
        budget_filerecord=f"{name}.sfr.cbc",
        pname="SFR-1",
    )
    all_tables = list(tables.values()) + [(replacement_tab, replacement_section)]
    for i, (fname, (x, h, n)) in enumerate(all_tables):
        flopy.mf6.ModflowUtlsfrtab(
            gwf,
            nrow=x.shape[0],
            ncol=3,
            table=[[xi, hi, ni] for xi, hi, ni in zip(x, h, n)],
            filename=fname,
            pname=f"TAB{i}",
            parent_file=sfr,
        )

    obs_file = f"{name}.sfr.obs"
    obs_dict = {
        f"{obs_file}.csv": [
            (f"depth{irch}", "depth", (irch,)) for irch in range(nreaches)
        ]
        + [("outflow", "ext-outflow", (nreaches - 1,))]
    }
    sfr.obs.initialize(
        filename=obs_file, digits=20, print_input=True, continuous=obs_dict
    )

    flopy.mf6.ModflowGwfoc(
        gwf,
        budget_filerecord=f"{name}.cbc",
        saverecord=[("BUDGET", "ALL")],
    )
    return sim, None


def check_output(idx, test):
    name = cases[idx]
    obs_pth = os.path.join(test.workspace, f"{name}.sfr.obs.csv")
    obs = flopy.utils.Mf6Obs(obs_pth).get_data()
    assert obs.shape[0] == nper, f"expected {nper} observation times"

    flows = np.abs(obs["OUTFLOW"])
    assert np.allclose(flows, inflows), "outflow not equal to inflow"

    for iper in range(nper):
        q = float(flows[iper])
        for irch in range(nreaches):
            section = section_for(irch, iper)
            if section is None:
                x = np.array([rwid])
                h = np.array([0.0])
                n = np.array([roughs[iper]])
            else:
                x = section[0] * rwid
                h = section[1]
                n = section[2] * roughs[iper]
            expected = get_depths(q, x, h, roughness=n, slope=slope)[0]
            depth = obs[f"DEPTH{irch}"][iper]
            assert np.isclose(depth, expected), (
                f"period {iper + 1}, reach {irch + 1} "
                f"({reach_sections[irch]}): flow {q}, depth {depth}, "
                f"expected {expected}"
            )


@pytest.mark.parametrize("idx, name", enumerate(cases))
def test_mf6model(idx, name, function_tmpdir, targets):
    test = TestFramework(
        name=name,
        workspace=function_tmpdir,
        targets=targets,
        build=lambda t: build_models(idx, t),
        check=lambda t: check_output(idx, t),
    )
    test.run()
