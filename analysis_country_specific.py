import csv
from collections import defaultdict
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
from adjustText import adjust_text
from matplotlib.patches import FancyArrowPatch

import util
import analysis_main
from coal_export.common import modify_avoided_emissions_based_on_coal_export

matplotlib.use("agg")


def flatten_list_of_list(xss):
    return [x for xs in xss for x in xs]


# Countries that we have data for, for unilateral action.
# We intentionally exclude XK.
unilateral_countries = {
    "MM",
    "TZ",
    "GB",
    "HU",
    "RO",
    "TH",
    "CO",
    "US",
    "ZM",
    "MN",
    "PL",
    "KG",
    "ZW",
    "DE",
    "VN",
    "TJ",
    "RU",
    "CA",
    "TR",
    "LA",
    "BR",
    "NG",
    "IR",
    "MK",
    "RS",
    "UA",
    "MW",
    "ID",
    "PK",
    "KZ",
    "ME",
    "AU",
    "MX",
    "BG",
    "SK",
    "MZ",
    "JP",
    "CN",
    "ES",
    "MG",
    "ZA",
    "ET",
    "CL",
    "GR",
    "CD",
    "NE",
    "NO",
    "PE",
    "SI",
    "UZ",
    "IN",
    "CZ",
    "PH",
    "VE",
    "AR",
    "BA",
    "BD",
    "BW",
    "GE",
    "NZ",
}
G7 = "US JP GB DE IT FR CA".split()
EU = "AT BE BG CY CZ DK EE FI FR DE GR HU HR IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
eurozone = "AT BE HR CY EE FI FR DE GR IE IT LV LT LU MT NL PT SK SI ES".split()
# Largest by avoided emissions
# Taken from avoided_emissions_nonadjusted.csv (see Zulip).
by_avoided_emissions = "CN AU US IN RU ID ZA CA PL KZ CO DE MZ MN UA TR VN BW GR BR CZ BG RO TH RS GB UZ PH ZW NZ MX BD BA LA IR CL ES PK VE TZ HU ME SK ZM SI MG TJ MK GE AR MM JP KG MW NG NE PE NO ET CD".split()
countries_after_coal_export = "AE AF AG AM AO AR AT AU AW AZ BA BB BD BE BF BG BH BI BJ BM BN BO BR BS BW BY BZ CA CD CG CH CI CL CN CO CR CY CZ DE DK DO EC EE EG ES ET FI FJ FR GB GD GE GH GR GT GY HK HN HR HU ID IE IL IN IR IS IT JM JO JP KE KG KH KM KR KW KZ LA LB LC LK LS LT LU LV LY MA MD ME MG MK ML MM MN MS MT MU MV MW MX MY MZ NA NE NG NI NL NO NP NZ OM PA PE PF PH PK PL PS PT PY QA RO RS RU RW SA SC SE SG SI SK SN SV SZ TG TH TJ TN TR TT TZ UA UG US UY UZ VC VE VN XK YE ZA ZM ZW".split()
# Doesn't have SCC value
for c in "AG AW BB BF BH BM FJ GD HK LC MS MT MV NA PF PS SC SG XK".split():
    countries_after_coal_export.remove(c)


def apply_last_year(last_year):
    if last_year in [2030, 2035, 2070]:
        analysis_main.MID_YEAR = last_year
    else:
        # 2100 is included by default in the mid year of 2050.
        assert last_year in [2050, 2100], last_year
        analysis_main.MID_YEAR = 2050


def prepare_level_development():
    (
        iso3166_df,
        _,
        _,
        _,
        developed_country_shortnames,
    ) = util.prepare_from_climate_financing_data()
    developING_country_shortnames = util.get_developing_countries()
    emerging_country_shortnames = util.get_emerging_countries()

    levels = [
        "Developed Countries",
        "Developing Countries",
        "Emerging Market Countries",
    ]
    levels_map = {
        "Developed Countries": developed_country_shortnames,
        "Developing Countries": developING_country_shortnames,
        "Emerging Market Countries": emerging_country_shortnames,
    }
    return levels, levels_map, iso3166_df


def read_country_specific_scc_filtered():
    country_specific_scc = util.read_json("plots/country_specific_scc.json")
    # Remove these countries
    # Because they are in Oceania:
    # New Caledonia
    # Fiji
    # Solomon Islands
    # Vanuatu
    # They are not part of the 6 regions (Asia, Africa, NA,
    # LAC, Europe, AUS&NZ), nor are they part of the
    # developing, emerging, developed world.
    for country in ["NC", "FJ", "SB", "VU"]:
        del country_specific_scc[country]
    # NaN is also removed
    del country_specific_scc["NaN"]
    return country_specific_scc


def _do_sanity_check_for_calculate_cs_scc_data(
    unilateral_actor,
    isa_climate_club,
    bs,
    cs,
    bs_region,
    cs_region,
    unilateral_emissions,
    cumulative_benefit,
    global_benefit,
    global_emissions,
    unilateral_emissions_GtCO2,
    levels,
    cost_climate_club,
    benefit_climate_club,
):
    # Sanity check
    if unilateral_actor is None:
        return
    if unilateral_actor == "EMDE":
        return
    # SC1
    # We don't test based on region, because PG and WS are not part of
    # the 6 regions.
    # world_benefit_but_unilateral_action = sum(sum(v) for v in bs_region.values())
    world_benefit_but_unilateral_action = sum(sum(v) for v in bs.values())
    # Check that the computed world scc corresponds to the original world scc.
    if unilateral_emissions > 0:
        actual_world_scc = world_benefit_but_unilateral_action / unilateral_emissions
        assert math.isclose(
            actual_world_scc, util.social_cost_of_carbon
        ), actual_world_scc
    # SC2
    if not isa_climate_club:
        # The unilateral actor is a country
        # Cumulative benefit is the unilateral benefit of the country.
        ratio1 = cumulative_benefit / global_benefit
        ratio2 = unilateral_emissions_GtCO2 / global_emissions
        assert math.isclose(ratio1, ratio2), (ratio1, ratio2)
    else:
        # Unilateral action is either a region or level of development.
        # Double checking that they add up to the same amount
        if unilateral_actor in levels:
            assert math.isclose(cost_climate_club, sum(cs[unilateral_actor]))
            assert math.isclose(benefit_climate_club, sum(bs[unilateral_actor]))
        else:
            # Region
            actual = sum(cs_region[unilateral_actor])
            assert math.isclose(cost_climate_club, actual), (
                cost_climate_club,
                actual,
            )
            actual = sum(bs_region[unilateral_actor])
            assert math.isclose(benefit_climate_club, actual), (
                benefit_climate_club,
                actual,
            )


def calculate_country_specific_scc_data(
    unilateral_actor=None,
    ext="",
    to_csv=True,
    last_year=None,
    cost_name="cost",
):
    if last_year is None:
        last_year = 2100
    chosen_s2_scenario = f"2022-{last_year} 2DII + Net Zero 2050 Scenario"
    apply_last_year(last_year)
    costs_dict = analysis_main.calculate_each_countries_cost_with_cache(
        chosen_s2_scenario,
        "plots/country_specific_cost.json",
        ignore_cache=True,
        cost_name=cost_name,
    )
    out = analysis_main.run_cost1(x=1, to_csv=False, do_round=False)
    global_benefit = out[
        "Benefits of avoiding coal emissions including residual benefit (in trillion dollars)"
    ][chosen_s2_scenario]
    global_emissions = out["Total emissions avoided including residual (GtCO2)"][
        chosen_s2_scenario
    ]

    # In dollars/tCO2
    country_specific_scc = read_country_specific_scc_filtered()
    total_scc = sum(country_specific_scc.values())

    levels, levels_map, iso3166_df = prepare_level_development()
    region_countries_map, regions = analysis_main.prepare_regions_for_climate_financing(
        iso3166_df
    )
    _, iso2_to_country_name = util.get_country_to_region()

    unilateral_benefit = None
    unilateral_emissions = None

    isa_climate_club = unilateral_actor in (levels + regions + ["EMDE"])
    cost_climate_club = None
    benefit_climate_club = None
    benefit_of_country_doing_the_action = None
    if unilateral_actor is not None:
        # Generated from the Git branch unilateral_action_benefit
        if util.USE_NATURE_PAPER_SCC:
            cache_name = f"cache/unilateral_benefit_scc_nature_paper/unilateral_benefit_trillion_{last_year}.json"
        else:
            suffix = "_with_coal_export" if analysis_main.ENABLE_COAL_EXPORT else ""
            cache_name = (
                f"cache/unilateral_benefit_total_trillion_{last_year}{suffix}.json"
            )
        unilateral_benefit = util.read_json(cache_name)
        if isa_climate_club:
            unilateral_emissions = 0.0
            cost_climate_club = 0.0
            benefit_climate_club = 0.0
            if unilateral_actor in levels:
                group = levels_map[unilateral_actor]
            elif unilateral_actor == "EMDE":
                group = (
                    levels_map["Emerging Market Countries"]
                    + levels_map["Developing Countries"]
                )
            else:
                group = region_countries_map[unilateral_actor]
            for country in group:
                if country not in unilateral_benefit:
                    # Skip if we don't have the data for it.
                    continue
                # TODO we should have just used a JSON data of unilateral
                # emissions.
                ub = unilateral_benefit[country]
                scc = (
                    country_specific_scc[country]
                    / total_scc
                    * util.social_cost_of_carbon
                )
                unilateral_emissions += ub / scc
                cost_climate_club += costs_dict[country]
            # We have to first sum the emissions across the countries, in order
            # to get the benefit of the climate club.
            for country in group:
                if country not in country_specific_scc:
                    # Skip if we don't have scc data of the country.
                    continue
                scc = (
                    country_specific_scc[country]
                    / total_scc
                    * util.social_cost_of_carbon
                )
                benefit_climate_club += unilateral_emissions * scc
        else:
            benefit_of_country_doing_the_action = unilateral_benefit[unilateral_actor]
            scc = (
                country_specific_scc[unilateral_actor]
                / total_scc
                * util.social_cost_of_carbon
            )
            unilateral_emissions = benefit_of_country_doing_the_action / scc
    # From "trillion" tCO2 to Giga tCO2
    if unilateral_emissions is not None:
        unilateral_emissions_GtCO2 = unilateral_emissions * 1e3
    else:
        unilateral_emissions_GtCO2 = None
    # print("emissions Giga tCO2", unilateral_actor, unilateral_emissions_GtCO2)

    names = defaultdict(list)
    cs_level = defaultdict(list)
    bs_level = defaultdict(list)
    names_region = defaultdict(list)
    cs_region = defaultdict(list)
    bs_region = defaultdict(list)
    no_cost = []
    benefit_greater_than_cost = []
    costly = []
    table = pd.DataFrame(
        columns=[
            "iso2",
            # Commented out so for the website purpose, so that we use
            # consistent country naming according to ISO 3166.
            # "country_name",
            "net_benefit",
            "benefit",
            "cost",
            "country_specific_scc",
        ]
    )
    climate_club_countries = None
    if isa_climate_club:
        if unilateral_actor in levels:
            climate_club_countries = levels_map[unilateral_actor]
        elif unilateral_actor == "EMDE":
            climate_club_countries = (
                levels_map["Emerging Market Countries"]
                + levels_map["Developing Countries"]
            )
        else:
            climate_club_countries = region_countries_map[unilateral_actor]

    cumulative_benefit = 0.0  # For sanity check
    actual_size = 0  # For sanity check
    for country, unscaled_scc in country_specific_scc.items():
        if country not in costs_dict:
            c = 0.0
        else:
            c = costs_dict[country]
            if unilateral_actor is not None:
                if isa_climate_club:
                    if country not in climate_club_countries:
                        c = 0.0
                elif country != unilateral_actor:
                    # unilateral_actor is 1 country
                    c = 0.0
        cs_scc_scale = unscaled_scc / total_scc
        if unilateral_actor is not None:
            scc = util.social_cost_of_carbon * cs_scc_scale
            b = unilateral_emissions * scc
            if not isa_climate_club and unilateral_actor == country:
                # SC3
                # Sanity check for when the unilateral actor is 1 country only.
                assert math.isclose(b, benefit_of_country_doing_the_action)
        else:
            # Global action
            b = cs_scc_scale * global_benefit
        cumulative_benefit += b

        net_benefit = b - c
        table = pd.concat(
            [
                table,
                pd.DataFrame(
                    [
                        {
                            "iso2": country,
                            # Commented out so for the website purpose, so that we use
                            # consistent country naming according to ISO 3166.
                            # "country_name": iso2_to_country_name[country],
                            "net_benefit": net_benefit,
                            "benefit": b,
                            "cost": c,
                            "country_specific_scc": unscaled_scc,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )

        if math.isclose(c, 0.0):
            no_cost.append(country)
        elif b >= c:
            benefit_greater_than_cost.append(country)
        else:
            costly.append(country)
        if unilateral_actor == "EMDE":
            if (country in levels_map["Developing Countries"]) or (
                country in levels_map["Emerging Market Countries"]
            ):
                cs_level["EMDE"].append(c)
                bs_level["EMDE"].append(b)
                names["EMDE"].append(country)
            elif country in levels_map["Developed Countries"]:
                cs_level["Developed Countries"].append(c)
                bs_level["Developed Countries"].append(b)
                names["Developed Countries"].append(country)
        else:
            if country in levels_map["Developed Countries"]:
                cs_level["Developed Countries"].append(c)
                bs_level["Developed Countries"].append(b)
                names["Developed Countries"].append(country)
            elif country in levels_map["Developing Countries"]:
                cs_level["Developing Countries"].append(c)
                bs_level["Developing Countries"].append(b)
                names["Developing Countries"].append(country)
            elif country in levels_map["Emerging Market Countries"]:
                cs_level["Emerging Market Countries"].append(c)
                bs_level["Emerging Market Countries"].append(b)
                names["Emerging Market Countries"].append(country)
            else:
                print("Skipping", country)

        part_of_region = False
        for region in regions:
            if country in region_countries_map[region]:
                cs_region[region].append(c)
                bs_region[region].append(b)
                names_region[region].append(country)
                part_of_region = True
                break
        if not part_of_region:
            print("Not part of any region", country)
    print("country-specific country count", len(country_specific_scc))
    print("No cost", len(no_cost))
    print("benefit >= cost", len(benefit_greater_than_cost), benefit_greater_than_cost)
    print("cost > benefit", len(costly), costly)
    actual_size += len(no_cost) + len(benefit_greater_than_cost) + len(costly)
    assert actual_size == len(country_specific_scc), (
        actual_size,
        len(country_specific_scc),
    )

    # Sanity check
    _do_sanity_check_for_calculate_cs_scc_data(
        unilateral_actor,
        isa_climate_club,
        bs_level,
        cs_level,
        bs_region,
        cs_region,
        unilateral_emissions,
        cumulative_benefit,
        global_benefit,
        global_emissions,
        unilateral_emissions_GtCO2,
        levels,
        cost_climate_club,
        benefit_climate_club,
    )

    if to_csv:
        table = table.sort_values(by="net_benefit", ascending=False)
        table.to_csv(
            f"plots/country_specific_table{ext}.csv", index=False, float_format="%.5f"
        )
    return (
        cs_level,
        bs_level,
        names,
        cs_region,
        bs_region,
        names_region,
        unilateral_emissions_GtCO2,
    )


def do_country_specific_scc_part3():
    raise Exception("This is not yet sanity checked")
    emerging = "Emerging Market Countries"
    (
        cs_emerging,
        bs_emerging,
        names_emerging,
        _,
        _,
        _,
        _,
    ) = calculate_country_specific_scc_data(
        unilateral_actor=emerging,
        to_csv=False,
    )
    cs_emerging = dict(sorted(cs_emerging.items()))
    bs_emerging = dict(sorted(bs_emerging.items()))
    names_emerging = dict(sorted(names_emerging.items()))
    developing = "Developing Countries"
    (
        cs_developing,
        bs_developing,
        names_developing,
        _,
        _,
        _,
        _,
    ) = calculate_country_specific_scc_data(
        unilateral_actor=developing,
        to_csv=False,
    )
    cs_developing = dict(sorted(cs_developing.items()))
    bs_developing = dict(sorted(bs_developing.items()))
    names_developing = dict(sorted(names_developing.items()))
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    plt.sca(axs[0])
    for level, c in cs_emerging.items():
        total_c = sum(c)
        total_b = sum(bs_emerging[level])
        plt.plot(
            total_c, total_b, linewidth=0, marker="o", label=level, fillstyle="none"
        )
    # 45 degree line
    axs[0].axline([0, 0], [0.05, 0.05])
    plt.xlabel("PV country-specific costs (bln dollars)")
    plt.ylabel("PV country-specific benefits (bln dollars)")
    plt.title(emerging)

    plt.sca(axs[1])
    for level, c in cs_developing.items():
        total_c = sum(c)
        total_b = sum(bs_developing[level])
        plt.plot(
            total_c, total_b, linewidth=0, marker="o", label=level, fillstyle="none"
        )
    # 45 degree line
    axs[1].axline([0, 0], [0.05, 0.05])
    plt.xlabel("PV country-specific costs (bln dollars)")
    plt.ylabel("PV country-specific benefits (bln dollars)")
    plt.title(developing)

    # Deduplicate labels
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(
        by_label.values(),
        by_label.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=len(by_label.values()),
    )
    plt.tight_layout()

    util.savefig("country_specific_scatter_part3", tight=True)


def do_country_specific_scc_part4():
    # We save to CSV so that the data is shown in the website.
    cs, bs, _, _, bs_region, _, _ = calculate_country_specific_scc_data(
        unilateral_actor=None,
        ext="_part4",
        to_csv=False,
    )

    # Sanity check
    # SC4
    # The circles in the plot add up to baseline global benefit.
    # 114.04 is the global benefit under baseline settings.
    actual_global_benefit = sum(sum(b) for b in bs.values())
    assert math.isclose(
        actual_global_benefit, 114.04380627502013
    ), actual_global_benefit
    actual_global_benefit = sum(sum(b) for b in bs_region.values())
    # This is not 114.04, because PG and WS are not part of the 6 regions (they
    # are in Oceania).
    assert math.isclose(actual_global_benefit, 114.025120520287), actual_global_benefit
    # SC5
    # Cost
    global_cost = 29.03104345418096  # Hardcoded for fast computation.
    # Cost for Kosovo. To be excluded.
    cost_XK = 0.03241056086650181
    actual = sum(sum(c) for c in cs.values())
    assert math.isclose(actual, global_cost - cost_XK)

    plt.figure()
    ax = plt.gca()

    def mul_1000(x):
        return [i * 1e3 for i in x]

    # Multiplication by 1000 converts to billion dollars
    for level, c in cs.items():
        plt.plot(
            mul_1000(c),
            mul_1000(bs[level]),
            linewidth=0,
            marker="o",
            label=level,
            fillstyle="none",
        )
    # 45 degree line
    ax.axline([0, 0], [1, 1])
    plt.xlabel("PV country costs (bln dollars)")
    plt.ylabel("PV country benefits (bln dollars)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    axis_limit = 45_000
    plt.xlim(5e-2, axis_limit)
    plt.ylim(5e-2, axis_limit)
    plt.legend()
    util.savefig("country_specific_scatter_part4")


def calculate_global_benefit(last_year=None):
    if last_year is None:
        last_year = 2100
    out = analysis_main.run_cost1(x=1, to_csv=False, do_round=False, plot_yearly=False)
    chosen_s2_scenario = f"2022-{last_year} 2DII + Net Zero 2050 Scenario"
    property = "Benefits of avoiding coal emissions including residual benefit (in trillion dollars)"
    global_benefit = out[property][chosen_s2_scenario]
    return global_benefit


def do_country_specific_scc_part5():
    regions = [
        "Asia",
        "Africa",
        "North America",
        "Latin America & the Carribean",
        "Europe",
        "Australia & New Zealand",
    ]

    git_branch = util.get_git_branch()
    fname = f"cache/country_specific_data_part5_git_{git_branch}.json"
    if os.path.isfile(fname):
        content = util.read_json(fname)
        cs_region_combined = content["unilateral_cost"]
        bs_region_combined = content["unilateral_benefit"]
        zerocost = content["freeloader_benefit"]
        global_benefit_by_region = content["global_benefit"]
    else:
        cs_region_combined = {}
        bs_region_combined = {}
        zerocost = {}

        # We round everything to 6 digits, and so the precision is thousand dollars.
        def do_round(x):
            return round(x, 6)

        # This variable is for sanity check
        unilateral_emissions_cumulative = 0.0

        for group in regions:
            unilateral_actor = group
            (
                _,
                _,
                _,
                cs_region,
                bs_region,
                _,
                unilateral_emissions_GtCO2,
            ) = calculate_country_specific_scc_data(
                unilateral_actor=unilateral_actor,
                ext="",
                to_csv=False,
            )
            cs_region_combined[group] = do_round(sum(cs_region[group]))
            bs_region_combined[group] = do_round(sum(bs_region[group]))
            # group is the entity doing the unilateral action, while the
            # regions inside the dict is the one who gets benefit with zero
            # cost.
            zerocost[group] = {
                k: do_round(sum(v)) for k, v in bs_region.items() if k != group
            }
            unilateral_emissions_cumulative += unilateral_emissions_GtCO2

        # Sanity check
        # SC6
        # Make sure the unilateral emissions, if summed, is the same as baseline result.
        # It's not 1425.55 because XK is excluded from the 6 regions.
        assert math.isclose(
            unilateral_emissions_cumulative, 1424.1494924127742
        ), unilateral_emissions_cumulative

        # This code chunk is used to calculate global_benefit_by_region
        global_benefit = calculate_global_benefit()
        scc_dict = read_country_specific_scc_filtered()
        unscaled_global_scc = sum(scc_dict.values())
        iso3166_df = util.read_iso3166()
        region_countries_map, _ = analysis_main.prepare_regions_for_climate_financing(
            iso3166_df
        )
        global_benefit_by_region = {}
        # End of global_benefit_by_region preparation

        for region in cs_region_combined.keys():
            countries = region_countries_map[region]
            scc_scale = (
                sum(scc_dict.get(c, 0.0) for c in countries) / unscaled_global_scc
            )
            # Benefit to 1 region if everyone in the world takes action
            global_benefit_by_region[region] = do_round(global_benefit * scc_scale)

        with open(fname, "w") as f:
            json.dump(
                {
                    "unilateral_cost": cs_region_combined,
                    "unilateral_benefit": bs_region_combined,
                    "freeloader_benefit": zerocost,
                    "global_benefit": global_benefit_by_region,
                },
                f,
            )

    # Sanity check
    # SC7
    # The closed circles in the plot add up to baseline global benefit.
    # This is not 114.04 (baseline number), because PG and WS are not part of
    # the 6 regions (they are in Oceania).
    sum_global_benefit_by_region = sum(global_benefit_by_region.values())
    # rel_tol is 1e-6 because previously we round everything to 6 decimals.
    assert math.isclose(
        sum_global_benefit_by_region, 114.025120, rel_tol=1e-6
    ), sum_global_benefit_by_region
    # SC8
    # The open circles and the lots of circles in the left plot add up to
    # baseline global benefit.
    all_freeloader_benefit = sum(sum(g.values()) for g in zerocost.values())
    all_unilateral_benefit = sum(bs_region_combined.values())
    actual_benefit = all_freeloader_benefit + all_unilateral_benefit
    # This is not 114.04, because PG, WS, and XK are excluded. If they are
    # temporarily included, this should be 114.04.
    # rel_tol is 1e-6 because previously we round everything to 6 decimals.
    assert math.isclose(actual_benefit, 113.913292, rel_tol=1e-6), actual_benefit
    # SC9
    # Cost
    global_cost = 29.03104345418096  # Hardcoded for fast computation.
    # Cost for Kosovo. To be excluded.
    cost_XK = 0.03241056086650181
    actual = sum(cs_region_combined.values())
    # rel_tol is 1e-6 because previously we round everything to 6 decimals.
    assert math.isclose(actual, global_cost - cost_XK, rel_tol=1e-6)

    # For conversion from trillion to billion dollars
    def mul_1000(x):
        return [i * 1e3 for i in x]

    def mul_1000_scalar(x):
        return x * 1e3

    right = 2.5
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(4 * (1 + right) / right, 4),
        gridspec_kw={"width_ratios": [1, right]},
    )
    ax = axs[1]
    plt.sca(ax)
    # Reset color cycler
    ax.set_prop_cycle(None)
    # Unilateral benefit
    for region, c in cs_region_combined.items():
        label = region
        plt.plot(
            mul_1000_scalar(c),
            mul_1000_scalar(bs_region_combined[region]),
            linewidth=0,
            marker="o",
            label=label,
            fillstyle="none",
        )
        benefit = bs_region_combined[region]
        break_even_scc = c * util.social_cost_of_carbon / benefit

        print(
            "self",
            region,
            "cost",
            c,
            "benefit",
            benefit,
            "break-even scc",
            break_even_scc,
        )

    # We plot the global benefit
    ax.set_prop_cycle(None)
    for region, c in cs_region_combined.items():
        plt.plot(
            mul_1000_scalar(c),
            mul_1000_scalar(global_benefit_by_region[region]),
            linewidth=0,
            marker="o",
        )

    print("Freeloader benefit", zerocost)
    print("Unilateral benefit", bs_region_combined)
    print("Global benefit", global_benefit_by_region)

    # 45 degree line
    ax.axline([0.1, 0.1], [1, 1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    y_min, y_max = ax.get_ylim()
    axis_limit = y_max + 4
    plt.xlim(20, axis_limit)
    plt.ylim(20, axis_limit)
    plt.xlabel("PV country costs (bln dollars)")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=2,
    )
    plt.tight_layout()

    # zerocost
    ax = axs[0]
    plt.sca(ax)
    ax.set_yscale("log")
    plt.ylim(20, axis_limit)
    transposed = defaultdict(list)
    transposed_xs = defaultdict(list)
    markersize = 8
    for i, (group, content) in enumerate(zerocost.items()):
        xs = [i / 5 for _ in range(len(content))]
        plt.plot(
            xs,
            mul_1000(content.values()),
            linewidth=0,
            marker="o",
            label=group,
            fillstyle="none",
            markersize=markersize,
        )
        for k, v in content.items():
            transposed[k].append(v)
            transposed_xs[k].append(i / 5)
    # Reset color cycler
    ax.set_prop_cycle(None)
    for k in zerocost:
        plt.plot(
            transposed_xs[k],
            mul_1000(transposed[k]),
            linewidth=0,
            marker="o",
            label=f"{k} t",
            # fillstyle="none",
            markersize=markersize * 0.3,
        )

    # Finishing touch
    x_min, x_max = ax.get_xlim()
    x_min -= 0.1
    x_max *= 1.45
    x_mid = (x_min + x_max) / 2
    plt.xlim(x_min, x_max)
    ax.set_yticklabels([])
    plt.xticks([x_mid], [0])
    plt.subplots_adjust(wspace=0)
    plt.ylabel("PV country benefits (bln dollars)")

    util.savefig("country_specific_scatter_part5", tight=True)


def do_country_specific_scc_part6():
    top9 = "CN US IN AU RU ID ZA DE KZ".split()

    (
        _,
        iso3166_df_alpha2,
        _,
        _,
        _,
    ) = util.prepare_from_climate_financing_data()
    alpha2_to_full_name = iso3166_df_alpha2["name"].to_dict()

    git_branch = util.get_git_branch()
    fname = f"cache/country_specific_data_part6_git_{git_branch}.json"
    (
        cs_combined,
        bs_combined,
        zerocost,
        global_benefit_by_country,
    ) = common_prepare_cost_benefit_by_country(fname, top9)

    # Sanity check
    # SC11
    # Hardcoded for fast sanity check computation.
    # Global deal but benefit only to top9
    global_benefit = 114.04380627502013
    sum_global_benefit_by_country = sum(global_benefit_by_country.values())
    scc_dict = read_country_specific_scc_filtered()
    unscaled_global_scc = sum(scc_dict.values())
    expected = global_benefit * sum(scc_dict[c] for c in top9) / unscaled_global_scc
    # This is global action, but benefit only to top9
    assert math.isclose(sum_global_benefit_by_country, expected)

    # For conversion from trillion to billion dollars
    def mul_1000(x):
        return [i * 1e3 for i in x]

    def mul_1000_scalar(x):
        return x * 1e3

    right = 2.5
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(4 * (1 + right) / right, 4),
        gridspec_kw={"width_ratios": [1, right]},
    )
    ax = axs[1]
    plt.sca(ax)
    # Reset color cycler
    ax.set_prop_cycle(None)
    fillstyle = "none"
    for group, c in cs_combined.items():
        label = alpha2_to_full_name[group]
        if label is not None:
            label = label.replace("United States of America", "USA")
        plt.plot(
            mul_1000_scalar(c),
            mul_1000_scalar(bs_combined[group]),
            linewidth=0,
            marker="o",
            label=label,
            fillstyle=fillstyle,
        )
        benefit = bs_combined[group]
        break_even_scc = c * util.social_cost_of_carbon / benefit
        print(
            "self",
            group,
            "cost",
            c,
            "benefit",
            benefit,
            "break-even scc",
            break_even_scc,
        )

    print("Unilateral benefit", bs_combined)
    print("Global benefit", global_benefit_by_country)

    # We plot the global benefit
    ax.set_prop_cycle(None)
    for group, c in cs_combined.items():
        plt.plot(
            mul_1000_scalar(c),
            mul_1000_scalar(global_benefit_by_country[group]),
            linewidth=0,
            marker="o",
        )

    # 45 degree line
    ax.axline([0.1, 0.1], [1, 1])
    ax.set_xscale("log")
    ax.set_yscale("log")
    plt.xlabel("PV country costs (bln dollars)")
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=3,
    )
    plt.tight_layout()
    y_min_ori, y_max_ori = ax.get_ylim()

    # zerocost
    ax = axs[0]
    plt.sca(ax)
    ax.set_yscale("log")
    for i, (k, v) in enumerate(zerocost.items()):
        plt.plot(
            [i / 5 for _ in range(len(v))],
            mul_1000(v.values()),
            linewidth=0,
            marker="o",
            label=k,
            fillstyle="none",
            markersize=4.8,
        )
    y_min_zero, y_max_zero = ax.get_ylim()
    y_min, y_max = min(y_min_ori, y_min_zero), max(y_max_ori, y_max_zero)

    plt.ylim(y_min, y_max)

    # Finishing touch
    x_min, x_max = ax.get_xlim()
    x_min -= 0.1
    x_max *= 1.45
    x_mid = (x_min + x_max) / 2
    plt.xlim(x_min, x_max)
    ax.set_yticklabels([])
    plt.xticks([x_mid], [0])
    plt.subplots_adjust(wspace=0)
    plt.ylabel("PV country benefits (bln dollars)")

    # Rescale original plot to match zerocost range
    plt.sca(axs[1])
    plt.xlim(y_min, y_max)
    plt.ylim(y_min, y_max)

    util.savefig("country_specific_scatter_part6", tight=True)


def do_country_specific_scc_part7(
    country_doing_action, last_year=None, use_developed_for_zerocost=False
):
    """
    use_developed_for_zerocost makes it so that only the developed countries
    are shown in the zerocost plot.
    """
    (
        _,
        iso3166_df_alpha2,
        _,
        _,
        _,
    ) = util.prepare_from_climate_financing_data()
    alpha2_to_full_name = iso3166_df_alpha2["name"].to_dict()

    # We round to 3 decimal digits instead of 6 because the unit is billion
    # dollars.
    def round3(x):
        return round(x, 3)

    cs, bs, names, _, _, _, unilateral_emissions = calculate_country_specific_scc_data(
        unilateral_actor=country_doing_action,
        ext="",
        to_csv=False,
        last_year=last_year,
    )
    cost_country = None
    benefit_country = None
    for level, level_names in names.items():
        if country_doing_action not in level_names:
            continue
        location = level_names.index(country_doing_action)
        # Billion dollars
        cost_country = cs[level][location] * 1e3
        benefit_country = bs[level][location] * 1e3
        break

    # Calculating zerocost
    if use_developed_for_zerocost:
        level = "Developed Countries"
        # Billion dollars
        zerocost = [i * 1e3 for i in bs[level]]
    else:
        zerocost = defaultdict(float)
        zerocost_benefit_eu = 0.0
        zerocost_benefit_world = 0.0
        eu_remaining = set(EU)
        # Benefit to the countries that are in the G7 or the EU, counted once.
        zerocost_benefit_g7_or_eu = 0.0
        for level, level_names in names.items():
            location = None
            if country_doing_action in level_names:
                location = level_names.index(country_doing_action)
            for i, c in enumerate(level_names):
                # Billion dollars
                benefit_zc = bs[level][i] * 1e3
                assert c not in zerocost
                if i == location:
                    # This is the country doing the action, and so, not part of
                    # zerocost.
                    continue
                zerocost_benefit_world += benefit_zc
                if c in G7 or c in EU:
                    zerocost_benefit_g7_or_eu += benefit_zc
                if c in eu_remaining:
                    # WARNING This assumes the country doing the action is not part
                    # of EU.
                    zerocost_benefit_eu += benefit_zc
                    # Count each EU country only once, without mutating the
                    # module-level EU list.
                    eu_remaining.remove(c)
                if c in G7:
                    zerocost[c] = benefit_zc
        zerocost["G7"] = sum(zerocost[c] for c in G7)
        zerocost["EU"] = zerocost_benefit_eu
        # Rest of the world: everyone except the country doing the action (already
        # excluded from zerocost_benefit_world), the G7 and the EU.
        zerocost["ROW"] = zerocost_benefit_world - zerocost_benefit_g7_or_eu
        # Round to 3 decimal places
        zerocost = {k: round3(v) for k, v in zerocost.items()}
    print(zerocost)

    # This code chunk is used to calculate global_benefit_by_country
    global_benefit = calculate_global_benefit(last_year=last_year)
    scc_dict = read_country_specific_scc_filtered()
    unscaled_global_scc = sum(scc_dict.values())
    # End of global_benefit_by_country preparation

    # Benefit to 1 country if everyone in the world takes action
    # Billion dollars
    global_benefit_country = (
        global_benefit * scc_dict[country_doing_action] / unscaled_global_scc * 1e3
    )

    if not use_developed_for_zerocost:
        # Sanity check
        # SC12
        world_benefit_from_unilateral_action = zerocost_benefit_world + benefit_country
        expected = unilateral_emissions * util.social_cost_of_carbon
        assert math.isclose(world_benefit_from_unilateral_action, expected), (
            world_benefit_from_unilateral_action,
            expected,
        )

    make_common_freeloader_plot(
        alpha2_to_full_name,
        country_doing_action,
        cost_country,
        benefit_country,
        global_benefit_country,
        zerocost,
        use_developed_for_zerocost=use_developed_for_zerocost,
    )

    util.savefig(f"country_specific_scatter_part7_{country_doing_action}", tight=True)
    return {
        "unilateral_cost": cost_country,
        "unilateral_benefit": benefit_country,
        "global_benefit": global_benefit_country,
        "freeloader_benefit": zerocost,
    }


def common_prepare_cost_benefit_by_country(
    fname, countries, last_year=None, cost_name="cost"
):
    if os.path.isfile(fname):
        content = util.read_json(fname)
        cs_combined = content["unilateral_cost"]
        bs_combined = content["unilateral_benefit"]
        zerocost = content["freeloader_benefit"]
        global_benefit_by_country = content["global_benefit"]
    else:
        cs_combined = {}
        bs_combined = {}
        zerocost = {}
        # We round everything to 6 digits, and so the precision is thousand dollars.
        cumulative_emissions = 0.0
        for country_doing_action in countries:
            unilateral_actor = country_doing_action
            cs, bs, names, _, _, _, emissions = calculate_country_specific_scc_data(
                unilateral_actor=unilateral_actor,
                ext="",
                to_csv=False,
                last_year=last_year,
                cost_name=cost_name,
            )
            cumulative_emissions += emissions
            for level, level_names in names.items():
                if country_doing_action not in level_names:
                    continue
                location = level_names.index(country_doing_action)
                cs_combined[country_doing_action] = round(cs[level][location], 6)
                bs_combined[country_doing_action] = round(bs[level][location], 6)
            # Calculating zerocost
            _dict = {}
            for level, level_names in names.items():
                location = None
                if country_doing_action in level_names:
                    location = level_names.index(country_doing_action)
                for i, c in enumerate(level_names):
                    assert c not in _dict
                    if i == location:
                        continue
                    _dict[c] = round(bs[level][i], 6)
            zerocost[country_doing_action] = _dict

        # Sanity check
        # SC10
        # This is unilateral action by `countries`, but benefit to the world.
        all_freeloader_benefit = sum(sum(g.values()) for g in zerocost.values())
        all_unilateral_benefit = sum(bs_combined.values())
        actual_benefit = all_freeloader_benefit + all_unilateral_benefit
        expected = cumulative_emissions / 1e3 * util.social_cost_of_carbon
        # It is only approximately the same with 1e-5 tolerance, because the
        # benefit is rounded to 6 decimal points. See the previous lines.
        assert math.isclose(actual_benefit, expected, rel_tol=2e-5), (
            actual_benefit,
            expected,
        )

        # This code chunk is used to calculate global_benefit_by_country
        global_benefit = calculate_global_benefit(last_year=last_year)
        scc_dict = read_country_specific_scc_filtered()
        unscaled_global_scc = sum(scc_dict.values())
        global_benefit_by_country = {}
        # End of global_benefit_by_country preparation

        for c in cs_combined.keys():
            # Benefit to 1 country if everyone in the world takes action
            global_benefit_by_country[c] = (
                global_benefit * scc_dict[c] / unscaled_global_scc
            )

        with open(fname, "w") as f:
            json.dump(
                {
                    "unilateral_cost": cs_combined,
                    "unilateral_benefit": bs_combined,
                    "freeloader_benefit": zerocost,
                    "global_benefit": global_benefit_by_country,
                },
                f,
            )
    return cs_combined, bs_combined, zerocost, global_benefit_by_country


def do_country_specific_scc_part8():
    levels, levels_map, iso3166_df = prepare_level_development()
    cs, bs, _, _, bs_region, _, _ = calculate_country_specific_scc_data(
        unilateral_actor=None,
        to_csv=False,
    )

    fig = plt.figure()
    ax = plt.gca()

    def mul_1000(x):
        return [i * 1e3 for i in x]

    # Global action
    # Multiplication by 1000 converts to billion dollars
    for level in levels:
        plt.plot(
            mul_1000(cs[level]),
            mul_1000(bs[level]),
            linewidth=0,
            marker="o",
            label=level,
            # fillstyle="none",
        )

    # Local action
    # Reset color cycler
    ax.set_prop_cycle(None)
    git_branch = util.get_git_branch()
    for level_name, countries in levels_map.items():
        # Filter countries to only for the ones we have data for
        countries = [c for c in countries if c in unilateral_countries]
        fname = f"cache/country_specific_data_part8_git_{git_branch}_{level_name}.json"
        (
            cs_combined,
            bs_combined,
            zerocost,
            global_benefit_by_country,
        ) = common_prepare_cost_benefit_by_country(fname, countries)
        plt.plot(
            mul_1000(cs_combined.values()),
            mul_1000(bs_combined.values()),
            linewidth=0,
            marker="o",
            fillstyle="none",
        )

    # 45 degree line
    ax.axline([0, 0], [1, 1])
    plt.xlabel("PV country costs (bln dollars)")
    plt.ylabel("PV country benefits (bln dollars)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    axis_limit = 45_000
    plt.xlim(5e-4, axis_limit)
    plt.ylim(5e-4, axis_limit)
    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.01),
        ncol=3,
    )
    plt.tight_layout()
    util.savefig(f"country_specific_scatter_part8_git_{git_branch}", tight=True)


# The rule that picks the top countries to annotate, per time horizon. The
# longer the horizon, the more the ranking is about the burden of the phaseout
# relative to the means of the country.
RANK_BY_OF_LAST_YEAR = {
    2050: "gdp",
    2070: "climate_finance_need",
    2100: "climate_finance_need_over_gdp",
}
RANK_BY_LABEL = {
    "gdp": "GDP",
    "climate_finance_need": "cost",
    "climate_finance_need_over_gdp": "cost / GDP",
}

# The colours of the climate financing figure of the paper, which is
# for_nature_paper_2026/plot_climate_financing_barchart.py of the website
# repository, so that a group reads as the same group in both figures. The
# levels of development are its cool ramp (navy -> blue -> cyan) and the
# regions its warm categorical set.
GROUP_COLORS = {
    "Developed Countries": "#0B2C5A",
    "Emerging Market Countries": "#2E9BD6",
    "Developing Countries": "#6FD3C8",
    "Asia": "#D6331F",
    "Europe": "#EF7C2B",
    "North America": "#F0B429",
    "Australia & New Zealand": "#9C6B1E",
    "Africa": "#B5495B",
    "Latin America & the Carribean": "#7A4B8C",
}


# The parenthesised text of a heading is a qualifier of it rather than part of
# it, and so it is set apart instead of just wrapped onto the next line.
QUALIFIER_FONT = dict(fontsize="small", style="italic")
# Room, in points, that a column heading leaves under itself for its qualifier.
TITLE_PAD = 18


def do_country_specific_scc_part8_grid(last_years=(2050, 2070, 2100)):
    """Expand part 8 into a grid of panels, 1 column per time horizon."""
    _do_country_specific_scc_part8_grid_figure(last_years)


def _prepare_gdp_for_ranking():
    """GDP in market cap dollars, of the countries we have a GDP number for."""
    gdp = util.read_json("data/all_countries_gdp_marketcap_2022.json")
    return {
        country: value
        for country, value in gdp.items()
        if value is not None and not math.isnan(value)
    }


def _prepare_short_country_names():
    """Alpha-2 to a country name that is short enough to be an annotation.

    Starts from the concise names of util, and shortens further the ones that
    are still too long to fit in the empty space of a scatter panel.
    """
    names = util.prepare_alpha2_to_full_name_concise()
    names.update(
        {
            "AE": "UAE",
            "BA": "Bosnia",
            "BO": "Bolivia",
            "CD": "DR Congo",
            "CZ": "Czechia",
            "DO": "Dominican Rep.",
            "GB": "UK",
            "KP": "North Korea",
            "MD": "Moldova",
            "MK": "N. Macedonia",
            "SY": "Syria",
            "TR": "Turkey",
            "VN": "Vietnam",
        }
    )
    return names


def _make_ranking_value(rank_by, global_by_country, gdp):
    """The number that ranks a country within its group, per RANK_BY_OF_LAST_YEAR.

    global_by_country maps a country of the group to its (cost, benefit) when
    the whole world takes action, and so the climate finance of a country is
    the first element of its pair.
    """
    if rank_by == "gdp":
        return lambda c: gdp.get(c, 0.0)
    if rank_by == "climate_finance_need":
        return lambda c: global_by_country[c][0]
    assert rank_by == "climate_finance_need_over_gdp", rank_by

    def ranking_value(c):
        # A country we have no GDP for ranks last, because its ratio cannot be
        # compared with the ones of the others.
        country_gdp = gdp.get(c)
        if not country_gdp:
            return 0.0
        return global_by_country[c][0] / country_gdp

    return ranking_value


def _annotate_country_pairs(ax, annotations, static_points, fontsize=10):
    """Annotate 1 country name per country, shared by the 2 markers.

    annotations is a list of (name, points), with points the 1 or 2 markers of
    the country. The names are laid out by adjustText into the empty spaces of
    the panel, repelled by each other and by every marker of static_points, and
    then 1 arrow is drawn from the name to each of its markers.
    """
    if not annotations:
        return
    texts = []
    for name, points in annotations:
        # Start the name at the midpoint of its markers, which on log-log axes
        # is the geometric mean.
        x = math.exp(sum(math.log(p[0]) for p in points) / len(points))
        y = math.exp(sum(math.log(p[1]) for p in points) / len(points))
        texts.append(
            ax.text(
                x,
                y,
                name,
                fontsize=fontsize,
                # So that a name stays readable on the rare occasion that it
                # cannot be laid out away from every marker.
                bbox=dict(
                    boxstyle="square,pad=0.1",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.7,
                ),
            )
        )
    adjust_text(
        texts,
        x=[p[0] for p in static_points],
        y=[p[1] for p in static_points],
        ax=ax,
        # The markers are already all in static_points, and so there is no need
        # to also repel the names from the midpoints they start at.
        avoid_self=False,
        # Only a weak pull back to the midpoint, so that the names are free to
        # travel to the empty spaces of the panel, of which there are many now
        # that a panel only draws the countries it names. Weak rather than
        # absent, so that a name that has room next to its own markers keeps a
        # short arrow instead of drifting across the panel.
        force_pull=(0.15, 0.15),
        force_text=(2.0, 2.2),
        force_static=(0.6, 0.7),
        # A large initial explosion, so that a name that starts in the middle
        # of the crowded band of markers gets out of it in one go.
        force_explode=(0.6, 0.8),
        explode_radius=200,
        expand=(2.6, 2.6),
        # Per panel, in seconds. Raising it does not buy a better layout: the
        # annotated panels already run to the limit without converging, because
        # what is left is a crowded corner rather than too few iterations.
        time_lim=15,
    )
    # The arrows are drawn by hand instead of by adjustText, because adjustText
    # only draws 1 arrow per name, to the point the name started at, while here
    # each name has to point at both markers of its country.
    for text, (_, points) in zip(texts, annotations):
        for point in points:
            ax.add_patch(
                FancyArrowPatch(
                    posA=text.get_position(),
                    posB=point,
                    # Clips the arrow at the bounding box of the name, so that
                    # it starts at the edge of the text instead of its center.
                    patchA=text,
                    transform=ax.transData,
                    arrowstyle="-",
                    color="gray",
                    linewidth=0.4,
                    shrinkB=2,
                )
            )


def _do_country_specific_scc_part8_grid_figure(last_years):
    """Plot 1 grid figure of part 8.

    The 4 rows come in 2 pairs: the first pair groups the countries by level of
    development, the second one by region. Within a pair, the top panel holds
    every country and the bottom one keeps only the top countries of each
    group, which it annotates with their name. There is 1 column per time
    horizon in last_years.

    Within a panel, the filled marker is the country benefit when the whole
    world takes action, and the hollow marker of the same color is the benefit
    the country gets when it is the only one taking action.

    The annotation is 1 country name per country, with 1 arrow from the name to
    each of the 2 markers of the country. Which countries make the top of their
    group depends on the time horizon of the column, see RANK_BY_OF_LAST_YEAR.
    """
    levels, levels_map, iso3166_df = prepare_level_development()
    region_countries_map, regions = analysis_main.prepare_regions_for_climate_financing(
        iso3166_df
    )
    git_branch = util.get_git_branch()
    gdp = _prepare_gdp_for_ranking()
    short_names = _prepare_short_country_names()
    # ncol of the legend of the row pair. The 2 legends sit one above the other
    # at the right edge of the grid, and so both are laid out in a single
    # column to keep them the same width.
    # The last element is the number of annotated countries per group, None for
    # the plain panel of the pair. The regions are fewer and larger than the
    # levels of development, and so fewer countries per group are annotated, to
    # keep the panels readable.
    groupings = [
        ("level", "By level of development", levels, levels_map, 1, None),
        ("level", "By level of development", levels, levels_map, 1, 5),
        ("region", "By region", regions, region_countries_map, 1, None),
        ("region", "By region", regions, region_countries_map, 1, 3),
    ]
    # The row of each pair that carries the legend of the pair.
    legend_rows = [0, 2]

    def mul_1000(x):
        # Converts trillion to billion dollars
        return [i * 1e3 for i in x]

    fig, axs = plt.subplots(
        len(groupings),
        len(last_years),
        figsize=(5 * len(last_years), 4.5 * len(groupings)),
        sharex=True,
        sharey=True,
        # So that axs stays 2D even when there is a single column.
        squeeze=False,
    )
    # (ax, annotations, static_points) of each panel. The annotations are laid
    # out only after tight_layout, because adjustText needs the final size of
    # the panels.
    panels_to_annotate = []
    for col, last_year in enumerate(last_years):
        rank_by = RANK_BY_OF_LAST_YEAR[last_year]

        # Global action
        (
            cs_level,
            bs_level,
            names_level,
            cs_region,
            bs_region,
            names_region,
            _,
        ) = calculate_country_specific_scc_data(
            unilateral_actor=None,
            to_csv=False,
            last_year=last_year,
        )

        # Local action.
        # Calculated for all the countries at once instead of group by group,
        # because the numbers of a country don't depend on the grouping it is
        # put in, and so both columns of the row reuse them.
        fname = (
            f"cache/country_specific_data_part8_grid_git_{git_branch}_{last_year}.json"
        )
        cs_combined, bs_combined, _, _ = common_prepare_cost_benefit_by_country(
            fname,
            sorted(unilateral_countries),
            last_year=last_year,
        )

        for row, (
            grouping_key,
            grouping_name,
            group_names,
            group_map,
            legend_ncol,
            top_k,
        ) in enumerate(groupings):
            ax = axs[row][col]
            plt.sca(ax)
            cs_global = {"level": cs_level, "region": cs_region}[grouping_key]
            bs_global = {"level": bs_level, "region": bs_region}[grouping_key]
            names_global = {"level": names_level, "region": names_region}[grouping_key]

            # (cost, benefit) of each country of a group when the whole world
            # takes action.
            global_by_country = {
                group: dict(
                    zip(names_global[group], zip(cs_global[group], bs_global[group]))
                )
                for group in group_names
            }

            # The countries the panel names, per group. A panel that names them
            # draws only them, and so this comes before the plotting. A panel
            # with no top_k keeps every country instead, and names none.
            selected = {}
            for group in group_names if top_k is not None else []:
                # Only the countries that have both markers are candidates, so
                # that the annotation always comes in a pair.
                candidates = [c for c in global_by_country[group] if c in cs_combined]
                ranking_value = _make_ranking_value(
                    rank_by, global_by_country[group], gdp
                )
                selected[group] = sorted(candidates, key=ranking_value, reverse=True)[
                    :top_k
                ]

            def is_drawn(country, group, top_k=top_k, selected=selected):
                return top_k is None or country in selected[group]

            # Every marker of the panel, so that the annotations can be laid
            # out in the empty spaces between them.
            static_points = []

            def remember(xs, ys, static_points=static_points):
                # Non-positive values are not visible on the log-log axes, and
                # adjustText cannot lay out anything around them.
                static_points.extend(
                    (x, y) for x, y in zip(xs, ys) if x > 0 and y > 0
                )
                return xs, ys

            # Global action
            for group in group_names:
                kept = [
                    i for i, c in enumerate(names_global[group]) if is_drawn(c, group)
                ]
                plt.plot(
                    *remember(
                        mul_1000([cs_global[group][i] for i in kept]),
                        mul_1000([bs_global[group][i] for i in kept]),
                    ),
                    linewidth=0,
                    marker="o",
                    label=group,
                    color=GROUP_COLORS[group],
                )

            # Local action, in the colour of the group, so that the 2 markers
            # of a country match.
            for group in group_names:
                # Filter to only the countries we have unilateral data for.
                countries = [
                    c
                    for c in group_map[group]
                    if c in cs_combined and is_drawn(c, group)
                ]
                plt.plot(
                    *remember(
                        mul_1000([cs_combined[c] for c in countries]),
                        mul_1000([bs_combined[c] for c in countries]),
                    ),
                    linewidth=0,
                    marker="o",
                    fillstyle="none",
                    color=GROUP_COLORS[group],
                )

            # Annotate the name of the drawn countries, once per country, with
            # 1 arrow to each of its 2 markers.
            annotations = []
            for group in group_names if top_k is not None else []:
                for c in selected[group]:
                    points = [
                        (cost * 1e3, benefit * 1e3)
                        for cost, benefit in [
                            global_by_country[group][c],
                            (cs_combined[c], bs_combined[c]),
                        ]
                        # Not visible on the log-log axes.
                        if cost > 0 and benefit > 0
                    ]
                    if points:
                        annotations.append((short_names.get(c, c), points))
            panels_to_annotate.append((ax, annotations, static_points))

            # 45 degree line
            ax.axline([0, 0], [1, 1])
            ax.set_xscale("log")
            ax.set_yscale("log")
            axis_limit = 45_000
            plt.xlim(5e-4, axis_limit)
            plt.ylim(5e-4, axis_limit)

            # Panel letter
            ax.text(
                0.03,
                0.96,
                "abcdefghijklmnop"[row * len(last_years) + col],
                transform=ax.transAxes,
                fontweight="bold",
                va="top",
            )
            if row == 0:
                # The time horizon of the column, and the rule that picks the
                # labelled countries of the column, as the heading of it. The
                # qualifier goes on its own line, in a smaller italic, and
                # TITLE_PAD is the room the heading leaves for it.
                ax.set_title(f"{last_year}", pad=TITLE_PAD)
                ax.text(
                    0.5,
                    1.0,
                    f"(top by {RANK_BY_LABEL[rank_by]})",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    **QUALIFIER_FONT,
                )
            if row == len(groupings) - 1:
                plt.xlabel("PV country costs (bln dollars)")
            if col == 0:
                plt.ylabel("PV country benefits (bln dollars)")
            elif col == len(last_years) - 1:
                # The grouping of the row, and the qualifier of a labelled row,
                # on the right edge of the grid. 2 texts rather than 2 lines of
                # 1 text, because only the second one is in the smaller italic
                # of a qualifier. Rotated by 270 the first line of a text is
                # the rightmost one, and so the qualifier is the one nearer to
                # the panel. The label sits at the same offset whether or not
                # the row has a qualifier, so that the 2 rows of a pair line
                # up.
                for offset, label, font in [(26, grouping_name, {})] + (
                    []
                    if top_k is None
                    else [
                        (13, f"(top {top_k} of each group labelled)", QUALIFIER_FONT)
                    ]
                ):
                    ax.annotate(
                        label,
                        xy=(1, 0.5),
                        xycoords="axes fraction",
                        xytext=(offset, 0),
                        textcoords="offset points",
                        rotation=270,
                        va="center",
                        ha="center",
                        **font,
                    )
    plt.tight_layout()

    for ax, annotations, static_points in panels_to_annotate:
        _annotate_country_pairs(ax, annotations, static_points)

    # 1 legend per row pair, because the 2 pairs group the countries
    # differently while the 2 rows of a pair share their groups. Each one is
    # boxed and centered on its own pair, so that it reads as belonging to the
    # 2 panels beside it rather than to the figure as a whole.
    #
    # Sat past the rightmost point of the last column, which is the row label
    # of the pair, and not past the right edge of the figure:
    # bbox_inches="tight" only trims what is beyond the legends, and so
    # anchoring them to the figure would leave the whole right margin as a gap
    # beside them.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_figure = fig.transFigure.inverted()
    right = max(
        ax.get_tightbbox(renderer).transformed(to_figure).x1 for ax in axs[:, -1]
    )
    # Past the row label rather than right next to it, so that the 2 do not
    # read as 1 block.
    pad_inches = 0.4
    for row in legend_rows:
        legend_ncol = groupings[row][4]
        handles, labels = axs[row][0].get_legend_handles_labels()
        pair = [axs[row][-1].get_position(), axs[row + 1][-1].get_position()]
        fig.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(
                right + pad_inches / fig.get_figwidth(),
                (pair[0].y1 + pair[1].y0) / 2,
            ),
            bbox_transform=fig.transFigure,
            ncol=legend_ncol,
            frameon=True,
            facecolor="#f2f2f2",
            edgecolor="#d0d0d0",
            framealpha=1,
        )
    util.savefig(
        f"country_specific_scatter_part8_grid_git_{git_branch}",
        tight=True,
    )


def make_common_freeloader_plot(
    alpha2_to_full_name,
    country_doing_action,
    cost,
    benefit,
    global_benefit,
    zerocost,
    use_developed_for_zerocost,
):
    right = 2.5
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(4 * (1 + right) / right, 4),
        gridspec_kw={"width_ratios": [1, right]},
    )
    ax = axs[1]
    plt.sca(ax)
    # Reset color cycler
    ax.set_prop_cycle(None)
    label = alpha2_to_full_name[country_doing_action]
    plt.plot(
        cost,
        benefit,
        linewidth=0,
        marker="o",
        label=label,
        fillstyle="none",
    )

    # We plot the global benefit
    ax.set_prop_cycle(None)
    plt.plot(
        cost,
        global_benefit,
        linewidth=0,
        marker="o",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    plt.xlabel("PV country costs (bln dollars)")
    y_min_ori, y_max_ori = ax.get_ylim()
    # 45 degree line
    ax.axline([y_min_ori, y_min_ori], [8, 8])

    # zerocost
    ax = axs[0]
    plt.sca(ax)
    ax.set_yscale("log")
    if use_developed_for_zerocost:
        # This is for part 7 when the zerocost is the entire developed countries
        plt.plot(
            [0] * len(zerocost),
            zerocost,
            color="tab:orange",
            linewidth=0,
            marker="o",
            fillstyle="none",
            markersize=4.8,
        )
    else:
        for k, v in zerocost.items():
            k = k.replace("US", "USA")
            if k == "GB":
                label = "GB"
            else:
                label = alpha2_to_full_name.get(k, k)
            plt.plot(
                0,
                v,
                linewidth=0,
                marker="o",
                label=label,
                fillstyle="none",
                markersize=4.8,
            )
    y_min_zero, y_max_zero = ax.get_ylim()
    y_min, y_max = min(y_min_ori, y_min_zero), max(y_max_ori, y_max_zero)
    # Increase y_max because the right plot has the circles at the edges.
    y_max *= 1.1
    # Decrease y_min slightly
    y_min *= 0.9

    plt.ylim(y_min, y_max)

    # Finishing touch
    x_min, x_max = ax.get_xlim()
    x_mid = (x_min + x_max) / 2
    ax.set_yticklabels([])
    plt.xticks([x_mid], [0])
    plt.subplots_adjust(wspace=0)
    plt.ylabel("PV country benefits (bln dollars)")

    # Rescale original plot to match zerocost range
    plt.sca(axs[1])
    plt.xlim(y_min, y_max)
    plt.ylim(y_min, y_max)

    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=4,
    )


def do_country_specific_scc_part9():
    (
        cs,
        bs,
        names,
        _,
        _,
        _,
        unilateral_emissions_GtCO2,
    ) = calculate_country_specific_scc_data(
        unilateral_actor="EMDE",
        ext="",
        to_csv=False,
    )
    git_branch = util.get_git_branch()
    cost_EMDE = (sum(cs["EMDE"]),)
    benefit_EMDE = sum(bs["EMDE"])
    # Global benefit
    global_benefit = calculate_global_benefit()
    scc_dict = read_country_specific_scc_filtered()
    unscaled_global_scc = sum(scc_dict.values())
    countries = names["EMDE"]
    scc_scale = sum(scc_dict.get(c, 0.0) for c in countries) / unscaled_global_scc
    global_benefit_EMDE = global_benefit * scc_scale
    # End global benefit

    right = 2.5
    fig, axs = plt.subplots(
        1,
        2,
        figsize=(4 * (1 + right) / right, 4),
        gridspec_kw={"width_ratios": [1, right]},
    )
    ax = axs[1]
    plt.sca(ax)
    # Reset color cycler
    ax.set_prop_cycle(None)
    plt.plot(
        cost_EMDE,
        benefit_EMDE,
        linewidth=0,
        marker="o",
        label="EMDE",
        fillstyle="none",
    )

    # We plot the global benefit
    ax.set_prop_cycle(None)
    plt.plot(
        cost_EMDE,
        global_benefit_EMDE,
        linewidth=0,
        marker="o",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    plt.xlabel("PV costs (bln dollars)")
    y_min_ori, y_max_ori = ax.get_ylim()
    # 45 degree line
    ax.axline([y_min_ori, y_min_ori], [8, 8])

    # zerocost
    freeloader_benefit_DE = sum(bs["Developed Countries"])
    # Sanity check
    assert math.isclose(freeloader_benefit_DE + global_benefit_EMDE, global_benefit)
    ax = axs[0]
    plt.sca(ax)
    ax.set_yscale("log")
    plt.plot(
        0,
        freeloader_benefit_DE,
        linewidth=0,
        marker="o",
        label="DE",
        color="tab:orange",
        fillstyle="none",
        markersize=4.8,
    )

    # Freeloader benefit for individual developed countries
    plt.plot(
        [0] * len(bs["Developed Countries"]),
        bs["Developed Countries"],
        linewidth=0,
        marker="o",
        label="Individual DE countries",
        color="tab:green",
        fillstyle="none",
        markersize=4.8,
    )

    y_min_zero, y_max_zero = ax.get_ylim()
    y_min, y_max = min(y_min_ori, y_min_zero), max(y_max_ori, y_max_zero)
    # Increase y_max because the right plot has the circles at the edges.
    y_max *= 1.1
    # Decrease y_min slightly
    y_min *= 0.9

    plt.ylim(y_min, y_max)

    # Finishing touch
    x_min, x_max = ax.get_xlim()
    x_mid = (x_min + x_max) / 2
    ax.set_yticklabels([])
    plt.xticks([x_mid], [0])
    plt.subplots_adjust(wspace=0)
    plt.ylabel("PV benefits (bln dollars)")

    # Rescale original plot to match zerocost range
    plt.sca(axs[1])
    plt.xlim(y_min, y_max)
    plt.ylim(y_min, y_max)

    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=3,
    )

    util.savefig(f"country_specific_scatter_part9_git_{git_branch}", tight=True)


def do_bruegel_heatmap():
    (
        _,
        _,
        _,
        _,
        developed_country_shortnames,
    ) = util.prepare_from_climate_financing_data()
    alpha2_to_full_name = util.prepare_alpha2_to_full_name_concise()

    # Exclude developed countries
    # Reduce from 60 to 47
    by_avoided_emissions_emde = [
        c for c in by_avoided_emissions if c not in developed_country_shortnames
    ]

    emerging_country_shortnames = util.get_emerging_countries()
    developING_country_shortnames = util.get_developing_countries()
    emde = emerging_country_shortnames + developING_country_shortnames
    emde_minus_cn = [c for c in emde if c != "CN"]
    emde_minus_cn_in = [c for c in emde if c not in ["CN", "IN"]]

    git_branch = util.get_git_branch()

    fname = f"cache/country_specific_data_bruegel_git_{git_branch}.json"
    (
        cs_combined,
        _,
        zerocost,
        _,
    ) = common_prepare_cost_benefit_by_country(fname, by_avoided_emissions_emde)

    EU_and_US = EU + ["US"]

    # fig, axs = plt.subplots(2, 2, figsize=(15, 15))
    plt.figure(figsize=(15, 15))

    for i in range(1):
        # if i == 0:
        #    topn = by_avoided_emissions_emde[:23]
        # else:
        #    topn = by_avoided_emissions_emde[23:]
        topn = by_avoided_emissions_emde

        # We split the heatmap into 2: first 20 developed, and last 20.
        for j in range(1):
            # plt.sca(axs[i, j])

            # if j == 0:
            #    developed_subset_y = developed_country_shortnames[:20]
            # else:
            #    developed_subset_y = developed_country_shortnames[20:]
            developed_subset_y = developed_country_shortnames

            # y axis
            donor_groups = [
                developed_country_shortnames,
                G7,
                EU_and_US,
                EU,
                eurozone,
                EU[:15],
                EU[:10],
                EU[:5],
                *[[c] for c in developed_subset_y],
            ]

            def get_net_benefit_composite(action_group):
                net_benefit = 0
                for country_doing_action, v in zerocost.items():
                    if country_doing_action not in action_group:
                        continue
                    net_benefit += (
                        sum(vv for kk, vv in v.items() if kk in group)
                        - cs_combined[country_doing_action]
                    )
                return net_benefit

            matrix = []
            for group in donor_groups:
                net_benefits = []

                # EMDE
                net_benefits.append(get_net_benefit_composite(emde))

                # EMDE - CN
                net_benefits.append(get_net_benefit_composite(emde_minus_cn))

                # EMDE - CN - IN
                net_benefits.append(get_net_benefit_composite(emde_minus_cn_in))

                # Individual countries
                for country_doing_action in topn:
                    if country_doing_action in developed_country_shortnames:
                        # Skip developed countries
                        continue
                    freeloader_benefit = sum(
                        vv
                        for kk, vv in zerocost[country_doing_action].items()
                        if kk in group
                    )
                    # In trillion dollars
                    net_benefit = freeloader_benefit - cs_combined[country_doing_action]
                    # For conversion from trillion to billion dollars
                    # net_benefit *= 1e3
                    net_benefits.append(net_benefit)

                matrix.append(net_benefits)

            yticklabels = [
                "D",
                "G7",
                "EU+US",
                "EU",
                "Eurozone",
                "EU top 15",
                "EU top 10",
                "EU top 5",
                *[alpha2_to_full_name[c] for c in developed_subset_y],
            ]

            sns.heatmap(
                matrix,
                xticklabels=["EMDE", "EMDE-CN", "EMDE-CN-IN"]
                + [
                    alpha2_to_full_name[c]
                    for c in topn
                    if c not in developed_country_shortnames
                ],
                yticklabels=yticklabels,
                annot=True,
                cmap="tab20c",
                fmt=".1f",
                annot_kws={"fontsize": 5},
                vmin=-20.2,  # -20.177
                vmax=37.5,  # 37.3  this is for global scc of 80
                # vmax=489.1,  # 489.02  this is for global scc from the Nature paper
            )
    util.savefig("bruegel", tight=True)
    plt.close()


def do_bruegel_2():
    git_branch = util.get_git_branch()
    if analysis_main.ENABLE_COAL_EXPORT:
        ae_csv_path = "./plots/avoided_emissions_modified_by_coal_export.csv"
        suffix = "_modified_with_coal_export"
        all_obj = countries_after_coal_export
    else:
        ae_csv_path = "./plots/avoided_emissions_nonadjusted.csv"
        suffix = ""
        all_obj = by_avoided_emissions
    avoided_emissions = pd.read_csv(ae_csv_path)

    (
        iso3166_df,
        iso3166_df_alpha2,
        _,
        _,
        developed_country_shortnames,
    ) = util.prepare_from_climate_financing_data()
    region_countries_map, _ = analysis_main.prepare_regions_for_climate_financing(
        iso3166_df
    )
    alpha2_to_full_name = iso3166_df_alpha2["name"].to_dict()
    full_name_to_alpha2 = {v: k for k, v in alpha2_to_full_name.items()}
    emerging_country_shortnames = util.get_emerging_countries()
    developING_country_shortnames = util.get_developing_countries()
    emde = emerging_country_shortnames + developING_country_shortnames
    emde_fullname = [alpha2_to_full_name.get(c, c) for c in emde]

    def get_level_development(country):
        a2 = full_name_to_alpha2[country]
        if a2 in developed_country_shortnames:
            return "Developed"
        elif a2 in developING_country_shortnames:
            return "Developing"
        return "Emerging Market"

    def get_region(country):
        a2 = full_name_to_alpha2[country]
        for name, countries in region_countries_map.items():
            if a2 in countries:
                return name
        return "N/A"

    avoided_emissions["level_development"] = avoided_emissions.Country.apply(
        get_level_development
    )
    avoided_emissions["region"] = avoided_emissions.Country.apply(get_region)
    avoided_emissions.to_csv(
        f"plots/bruegel/bruegel_2_{git_branch}_avoided_emissions_all{suffix}.csv",
        index=False,
    )
    ae_emde = avoided_emissions[avoided_emissions.Country.isin(emde_fullname)].copy()
    ae_emde.to_csv(
        f"plots/bruegel/bruegel_2_{git_branch}_avoided_emissions_emde{suffix}.csv",
        index=False,
    )

    # SCC of EMDE
    scc_dict = read_country_specific_scc_filtered()
    unscaled_global_scc = sum(scc_dict.values())
    scc_80_dict = None
    for name, filter_countries in [
        ("all", list(scc_dict.keys())),
        ("emde", emde),
        ("developed", developed_country_shortnames),
    ]:
        filtered_scc = {k: v for k, v in scc_dict.items() if k in filter_countries}
        data = {
            "name": [alpha2_to_full_name[c] for c in filtered_scc.keys()],
            "share (%)": [
                round(v / unscaled_global_scc * 100, 2) for v in filtered_scc.values()
            ],
            "absolute (total 80)": [
                round(v / unscaled_global_scc * 80, 2) for v in filtered_scc.values()
            ],
            "absolute (total nature paper)": [
                round(v, 2) for v in filtered_scc.values()
            ],
        }
        _df = pd.DataFrame.from_dict(data)
        _df.to_csv(
            f"plots/bruegel/bruegel_2_{git_branch}_scc_{name}{suffix}.csv", index=False
        )
        if name == "all":
            scc_80_dict = _df.set_index("name")["absolute (total 80)"].to_dict()

    def func(row):
        full_name = row.Country
        scc = scc_80_dict.get(full_name, 0)
        row["2100"] *= scc
        row["2050"] *= scc
        row["2030"] *= scc
        return row

    benefit_emde = ae_emde.apply(func, axis=1)
    benefit_emde.to_csv(
        f"plots/bruegel/bruegel_2_{git_branch}_benefit_emde{suffix}.csv", index=False
    )
    benefit_all = avoided_emissions.apply(func, axis=1)
    benefit_all.to_csv(f"plots/bruegel/bruegel_2_{git_branch}_benefit_all{suffix}.csv")

    # Cost
    def get_cost(cost_name, obj, obj_name):
        fname = f"cache/country_specific_data_bruegel_git_{git_branch}_{last_year}_{cost_name}_{obj_name}{suffix}.json"
        (
            cs_combined,
            _,
            zerocost,
            _,
        ) = common_prepare_cost_benefit_by_country(
            fname,
            obj,
            last_year=last_year,
            cost_name=cost_name,
        )
        return cs_combined

    emde_sorted_by_avoided_emissions = [c for c in by_avoided_emissions if c in emde]
    for name, obj in [
        ("emde", emde_sorted_by_avoided_emissions),
        ("all", all_obj),
    ]:
        cs_by_last_year_total = {}
        cs_by_last_year_investment_cost = {}
        cs_by_last_year_battery = defaultdict(dict)
        battery_cost_names = [
            "cost_battery_short",
            "cost_battery_long",
            "cost_battery_pe",
            "cost_battery_grid",
        ]
        if git_branch != "battery":
            battery_cost_names = []
        for last_year in [2030, 2050, 2100]:
            cs_combined_total = get_cost("cost", obj, name)
            cs_combined_investment_cost = get_cost("investment_cost", obj, name)
            for cost_name in battery_cost_names:
                cs_by_last_year_battery[cost_name][last_year] = get_cost(
                    cost_name, obj, name
                )
            cs_by_last_year_total[last_year] = cs_combined_total
            cs_by_last_year_investment_cost[last_year] = cs_combined_investment_cost

        with open(
            f"plots/bruegel/bruegel_2_{git_branch}_cost_{name}{suffix}.csv", "w"
        ) as csvfile:
            last_years = [2030, 2050, 2100]

            def create_column_multiple_years(columns):
                output = []
                for column in columns:
                    for year in last_years:
                        output.append(f"{column}_{year}")
                return output

            csvwriter = csv.writer(csvfile)
            csvwriter.writerow(
                [
                    "index",
                    "country",
                    *create_column_multiple_years(
                        [
                            "opportunity_cost",
                            "investment_cost",
                            "total_cost",
                            *battery_cost_names,
                        ]
                    ),
                ]
            )
            for i, a2 in enumerate(obj):
                full_name = alpha2_to_full_name[a2]
                opportunity_costs = [
                    round(
                        cs_by_last_year_total[last_year][a2]
                        - cs_by_last_year_investment_cost[last_year][a2],
                        6,
                    )
                    for last_year in last_years
                ]
                investment_costs = [
                    cs_by_last_year_investment_cost[last_year][a2]
                    for last_year in last_years
                ]
                total_costs = [
                    cs_by_last_year_total[last_year][a2] for last_year in last_years
                ]
                row = [i, full_name, *opportunity_costs, *investment_costs, *total_costs]
                for battery_cost_name, cs_last_years in cs_by_last_year_battery.items():
                    cs = [cs_last_years[last_year][a2] for last_year in last_years]
                    row += cs
                csvwriter.writerow(row)


def do_bruegel_4(action_groups):
    git_branch = util.get_git_branch()

    # For gov cost breakdown
    gdp2022 = util.read_json("./data/all_countries_gdp_marketcap_2022.json")
    gdp2022["UK"] = gdp2022["GB"]
    # Data source https://www.imf.org/external/datamapper/GG_DEBT_GDP@GDD/CHN/FRA/DEU/ITA/JPN/GBR/USA/FADGDWORLD
    imf_gov_debt_2022 = (
        pd.read_csv("./bruegel/imf-dm-export-20240205.csv")[
            ["General Government Debt (Percent of GDP)", "2022"]
        ]
        .set_index("General Government Debt (Percent of GDP)")["2022"]
        .to_dict()
    )
    alpha2_to_full_name = util.prepare_alpha2_to_full_name_concise()
    full_name_to_alpha2 = {v: k for k, v in alpha2_to_full_name.items()}
    amendment = {
        "Türkiye, Republic of": "TR",
        "Bosnia and Herzegovina": "BA",
        "China, People's Republic of": "CN",
        "Congo, Dem. Rep. of the": "CD",
        "Czech Republic": "CZ",
        "Korea, Republic of": "KR",
        "Kyrgyz Republic": "KG",
        "Micronesia, Fed. States of": "FM",
        "Moldova": "MD",
        "North Macedonia ": "MK",
        "Russian Federation": "RU",
        "Slovak Republic": "SK",
        "Taiwan Province of China": "TW",
        "United Kingdom": "GB",
        "United States": "US",
        "Vietnam": "VN",
    }
    full_name_to_alpha2 = {**full_name_to_alpha2, **amendment}

    imf_gov_debt_2022_percent = {
        full_name_to_alpha2[k]: v for k, v in imf_gov_debt_2022.items()
    }
    imf_gov_debt_2022_percent["UK"] = imf_gov_debt_2022_percent["GB"]
    # Missing data
    # Taken from https://www.ceicdata.com/en/indicator/south-africa/government-debt--of-nominal-gdp
    imf_gov_debt_2022_percent["ZA"] = 71.17
    # Taken from https://www.ceicdata.com/en/mozambique/government-finance-statistics
    imf_gov_debt_2022_percent["MZ"] = 130.30
    # Taken from https://www.ceicdata.com/en/indicator/botswana/national-government-debt
    imf_gov_debt_2022_percent["BW"] = 3581.92
    # End of for gov cost breakdown

    # For info, can be ignored
    if False:
        print("Country", "Gov_debt_percent", "GDP_2022")
        for country in ["CN", "JP", "GB", "US"]:
            print(
                alpha2_to_full_name[country],
                round(imf_gov_debt_2022_percent[country], 2),
                round(gdp2022[country] / 1e12, 2),
            )
        eu_gdp = sum(gdp2022[country] for country in EU)
        print(
            "EU",
            round(
                sum(
                    gdp2022[country] * imf_gov_debt_2022_percent[country]
                    for country in EU
                )
                / eu_gdp,
                2,
            ),
            round(eu_gdp / 1e12, 2),
        )
        exit()

    for public_funding_fraction in [1, 0.5, 0.2, 0.1]:
        # for last_year in [2030, 2050, 2100]:
        for last_year in [2030, 2050]:
            fname = f"cache/country_specific_data_bruegel_git_{last_year}_{git_branch}_cost.json"
            (
                cs_combined,
                _,
                zerocost,
                _,
            ) = common_prepare_cost_benefit_by_country(
                fname, by_avoided_emissions, last_year=last_year
            )
            fname = f"cache/country_specific_data_bruegel_git_{last_year}_{git_branch}_investment_cost.json"
            investment_cost = common_prepare_cost_benefit_by_country(
                fname,
                by_avoided_emissions,
                last_year=last_year,
                cost_name="investment_cost",
            )[0]

            def get_net_benefit_composite(action_group, group):
                net_benefit = 0
                for country_doing_action, v in zerocost.items():
                    if country_doing_action not in action_group:
                        continue
                    net_benefit += (
                        sum(vv for kk, vv in v.items() if kk in group)
                        - cs_combined[country_doing_action]
                        + (1 - public_funding_fraction)
                        * investment_cost[country_doing_action]
                    )
                return net_benefit

            donor_groups = {
                "CN": ["CN"],
                "JP": ["JP"],
                "EU": EU,
                "US": ["US"],
                "EU,US,JP,CA,UK": EU + ["US", "JP", "CA", "UK"],
            }

            identifier = git_branch
            if git_branch == "main" and analysis_main.ENABLE_COAL_EXPORT:
                identifier = "coal_export"
            elif git_branch == "battery" and analysis_main.ENABLE_COAL_EXPORT:
                identifier = "coal_export_over_battery"

            with open(
                f"plots/bruegel/bruegel_4_{last_year}_{identifier}_public_funding_{public_funding_fraction}.csv",
                "w",
            ) as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow(["country"] + list(donor_groups))
                for ag_name, ag in action_groups.items():
                    benefits = []
                    for group_name, group in donor_groups.items():
                        # benefits.append(round(get_net_benefit_composite(ag, group), 2))
                        benefits.append(int(get_net_benefit_composite(ag, group) * 1e3))
                    csvwriter.writerow([ag_name, *benefits])

            # Gov cost breakdown

            with open(
                f"plots/bruegel/bruegel_4_gov_cost_{last_year}_{identifier}_{public_funding_fraction}.csv",
                "w",
            ) as csvfile:
                csvwriter = csv.writer(csvfile)
                csvwriter.writerow(
                    [
                        "Country name",
                        "PV gov cost (billion $)",
                        "PV opp costs (billion $)",
                        "PV inv. costs (billion $)",
                        *flatten_list_of_list(
                            [
                                [
                                    f"% of {donor_name} GDP",
                                    "% of 2022 gov debt",
                                    "Change in (2022 gov debt/2022 GDP)%",
                                ]
                                for donor_name in donor_groups
                            ]
                        ),
                    ]
                )
                duration = last_year - (analysis_main.NGFS_PEG_YEAR + 1)
                for ag_name, ag in action_groups.items():
                    # Ignore developed countries
                    if ag_name in ["AU", "US", "CA", "DE", "GR"]:
                        continue
                    # Billions USD
                    opportunity_cost = round(
                        sum(
                            cs_combined[country] - investment_cost[country]
                            for country in ag
                            if country in cs_combined
                        )
                        * 1e3,
                        2,
                    )
                    ic = int(
                        public_funding_fraction
                        * sum(
                            investment_cost[country]
                            for country in ag
                            if country in investment_cost
                        )
                        * 1e3
                    )
                    gov_cost = int(opportunity_cost + ic)

                    row = [ag_name, gov_cost, opportunity_cost, ic]

                    for donor_name, dg in donor_groups.items():
                        # In dollars
                        gdp2022_donor = sum(gdp2022[country] for country in dg)
                        # In dollars
                        gov_debt = sum(
                            gdp2022[country] * imf_gov_debt_2022_percent[country] / 100
                            for country in dg
                        )

                        gov_cost_dollars = gov_cost * 1e9
                        cumulative_gdp = gdp2022_donor * duration
                        percent_of_gdp = round(
                            gov_cost_dollars / cumulative_gdp * 100, 2
                        )
                        percent_of_gov_debt = round(
                            gov_cost_dollars / gov_debt * 100, 2
                        )
                        change_in_gov_debt_over_gdp = round(
                            gov_cost_dollars / gdp2022_donor * 100, 2
                        )

                        row += [
                            percent_of_gdp,
                            percent_of_gov_debt,
                            change_in_gov_debt_over_gdp,
                        ]
                    csvwriter.writerow(row)


def do_bruegel_5(action_groups, enable_coal_export):
    yearly_avoided_emissions_by_country = util.read_json(
        "cache/unilateral_benefit_yearly_avoided_emissions_GtCO2_2100.json"
    )
    if enable_coal_export:
        # This is a roundabout way to account for coal export, but there is just no other simpler way.
        yearly_avoided_emissions_by_country = (
            modify_avoided_emissions_based_on_coal_export(
                yearly_avoided_emissions_by_country
            )
        )

    with open(
        f"plots/bruegel/bruegel_5_yearly_avoided_emissions_coal_export_{enable_coal_export}.csv",
        "w",
    ) as csvfile:
        csvwriter = csv.writer(csvfile)
        csvwriter.writerow(["country"] + list(range(2022, 2100 + 1)))

        total = 0
        for group, countries in action_groups.items():
            if group == "World":
                for c in countries:
                    if c not in yearly_avoided_emissions_by_country:
                        continue
                    total += sum(yearly_avoided_emissions_by_country[c])
                continue
            timeseries = None
            idx = 0
            while True:
                try:
                    timeseries = np.array(
                        yearly_avoided_emissions_by_country[countries[idx]]
                    )
                    break
                except KeyError:
                    idx += 1

            for c in countries[idx + 1 :]:
                if c not in yearly_avoided_emissions_by_country:
                    continue
                timeseries += yearly_avoided_emissions_by_country[c]
            csvwriter.writerow([group] + list(timeseries))
        print("Sanity check", total)


if __name__ == "__main__":
    if 1:
        # country specific scc
        # do_country_specific_scc_part3()

        # do_country_specific_scc_part4()
        # do_country_specific_scc_part5()
        # do_country_specific_scc_part6()
        # do_country_specific_scc_part8()
        do_country_specific_scc_part8_grid()
        # do_country_specific_scc_part9()
        exit()
        # do_country_specific_scc_part7("ID")
        # do_country_specific_scc_part7("ZA")
        # do_country_specific_scc_part7("VN")
        # do_country_specific_scc_part7("IN", use_developed_for_zerocost=True)
        # do_country_specific_scc_part7("CN", use_developed_for_zerocost=True)
        # do_bruegel_heatmap()
        # exit()
        analysis_main.ENABLE_COAL_EXPORT = True
        do_bruegel_2()
        analysis_main.ENABLE_COAL_EXPORT = False
        do_bruegel_2()
        exit()

        if 1:
            # EMDE-CN
            top20 = by_avoided_emissions[:20]
            emerging_country_shortnames = util.get_emerging_countries()
            developING_country_shortnames = util.get_developing_countries()
            emde = emerging_country_shortnames + developING_country_shortnames
            emde_minus_cn = [c for c in emde if c != "CN"]
            developed_country_shortnames = util.prepare_from_climate_financing_data()[4]
            top20_without_developed = [
                c for c in top20 if c not in developed_country_shortnames
            ]
            action_groups = {
                "EMDE-CN": emde_minus_cn,
                **{k: [k] for k in top20_without_developed},
            }
        else:
            # New grouping
            iso3166_df = util.read_iso3166()
            (
                region_countries_map,
                regions,
            ) = analysis_main.prepare_regions_for_climate_financing(iso3166_df)
            eurasia = "AM AZ GE KZ KG RU TJ TM UZ".split()
            southeast_asia = "BN KH ID LA MY MM PH SG TH VN".split()
            other_asia_min_cn_in = "AU BD JP KR KP MN NP NZ PK LK TW".split()
            action_groups = {
                "CN": ["CN"],
                "IN": ["IN"],
                # From https://www.iea.org/reports/scaling-up-private-finance-for-clean-energy-in-emerging-and-developing-economies
                "Southeast Asia": southeast_asia,
                # From https://www.iea.org/reports/scaling-up-private-finance-for-clean-energy-in-emerging-and-developing-economies
                "Other Asia-CN-IN": other_asia_min_cn_in,
                # "Total Asia-CN-IN": southeast_asia + other_asia_min_cn_in,
                "Africa": region_countries_map["Africa"],
                "Latin America & the Carribean": region_countries_map[
                    "Latin America & the Carribean"
                ],
                "Europe & Eurasia": list(set(region_countries_map["Europe"] + eurasia)),
                "Middle East": "BH IR IQ JO KW LB OM QA SA SY AE YE".split(),
                "World": flatten_list_of_list(list(region_countries_map.values())),
            }
        analysis_main.ENABLE_COAL_EXPORT = 1
        do_bruegel_4(action_groups)
        # for enable_coal_export in [True, False]:
        #     do_bruegel_5(action_groups, enable_coal_export)
