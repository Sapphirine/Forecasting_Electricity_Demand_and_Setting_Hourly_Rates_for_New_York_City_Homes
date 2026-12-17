"""Encode the committed replay state as RDF and query its provenance with SPARQL."""

import gzip
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, Literal, Namespace, RDF, URIRef, XSD
from rdflib.namespace import PROV

E = Namespace("https://example.org/nyc-energy/v1/")
QUERIES = Path(__file__).with_name("stream_queries")


def stamp(seconds):
    return Literal(
        pd.Timestamp(seconds, unit="s", tz="UTC").isoformat(), datatype=XSD.dateTime
    )


def money(x):
    return Literal(Decimal(str(round(float(x), 10))), datatype=XSD.decimal)


def query(graph, name):
    q = graph.query((QUERIES / (name + ".rq")).read_text())
    return pd.DataFrame(
        [[v.toPython() if v is not None else None for v in row] for row in q],
        columns=[str(v) for v in q.vars],
    )


def build_graph(db, out):
    g = Graph()
    g.bind("e", E)
    g.bind("prov", PROV)
    market = URIRef("https://mis.nyiso.com/public/P-2Alist.htm")
    realtime = URIRef("https://mis.nyiso.com/public/P-4Alist.htm")
    mos = URIRef("https://mesonet.agron.iastate.edu/mos/")
    stock = URIRef("https://doi.org/10.25984/1876417")
    for source in (market, realtime, mos, stock):
        g.add((source, RDF.type, PROV.Entity))

    def node(label, kind, **fields):
        resource = E[label]
        g.add((resource, RDF.type, E[kind]))
        for field, value in fields.items():
            g.add(
                (
                    resource,
                    E[field],
                    value if isinstance(value, Literal) else Literal(value),
                )
            )
        return resource

    months = pd.read_sql_query("SELECT * FROM monthly WHERE allowance=.02", db)
    ledgers = {}
    for x in months.itertuples():
        ledgers[(x.arm, x.month)] = node(
            f"ledger/{x.arm}/{x.month}",
            "ProtectedLedger",
            arm=x.arm,
            month=x.month,
            allowance=money(0.02),
            costUSD=money(x.cost),
            rebateUSD=money(x.rebate),
            marginUSD=money(x.margin),
            ledgerVersion=x.version,
        )
    days = pd.read_sql_query(
        """SELECT p.arm,p.date,p.month,count(*) AS hours,
        min(p.cutoff) AS cutoff,min(p.posted) AS posted,min(p.cycle) AS cycle,
        min(p.available) AS available,sum(f.cost) AS cost,sum(f.kwh) AS kwh
        FROM plan p JOIN fact f ON p.h=f.h AND p.arm=f.arm GROUP BY p.arm,p.date,p.month
        ORDER BY p.date,p.arm""",
        db,
    )
    for d in days.itertuples():
        k = f"{d.arm}/{d.date}"
        forecast = node("forecast/" + k, "DemandForecast", arm=d.arm)
        g.add((forecast, PROV.wasDerivedFrom, stock))
        p = node(
            "purchase/" + k,
            "PurchasePlan",
            date=d.date,
            arm=d.arm,
            cutoffUTC=stamp(d.cutoff),
        )
        g.add((p, PROV.wasDerivedFrom, forecast))
        tariff = node("tariff/" + k, "PostedTariff", postedUTC=stamp(d.posted))
        g.add((tariff, PROV.wasDerivedFrom, forecast))
        g.add((tariff, PROV.wasDerivedFrom, market))
        if pd.notna(d.cycle):
            cycle = node(
                "cycle/KLGA/" + str(int(d.cycle)),
                "WeatherCycle",
                cycleUTC=stamp(int(d.cycle)),
                availableUTC=stamp(int(d.available)),
                station="KLGA",
            )
            g.add((cycle, PROV.wasDerivedFrom, mos))
            g.add((forecast, PROV.wasDerivedFrom, cycle))
        settle = node(
            "settlement/" + k,
            "DailySettlement",
            hours=int(d.hours),
            deliveredKWh=money(d.kwh),
            costUSD=money(d.cost),
        )
        # Settlement record as a PROV entity, calculation as the activity that
        # used market inputs. Functional links speed cross-record SPARQL joins.
        run = node("settlement-run/" + k, "SettlementRun")
        g.add((run, RDF.type, PROV.Activity))
        g.add((settle, PROV.wasGeneratedBy, run))
        g.add((run, E.purchasePlan, p))
        g.add((run, E.postedTariff, tariff))
        g.add((p, E.demandForecast, forecast))
        g.add((tariff, E.demandForecast, forecast))
        for used in (p, tariff, realtime):
            g.add((run, PROV.used, used))
        g.add((ledgers[(d.arm, d.month)], PROV.wasDerivedFrom, settle))
    # Re-parse the serialized graph so the queries validate the actual deliverable.
    turtle = g.serialize(format="turtle", encoding="utf-8")
    (out / "provenance.ttl.gz").write_bytes(gzip.compress(turtle, mtime=0))
    restored = Graph()
    restored.parse(
        data=gzip.decompress((out / "provenance.ttl.gz").read_bytes()), format="turtle"
    )
    lineage = query(restored, "decision_lineage")
    summary = query(restored, "ledger_reconciliation")
    assert (
        len(lineage) == 368
        and len(summary) == 12
        and not lineage.duplicated(["date", "arm"]).any()
    )
    operational = lineage.query("arm=='weather'")
    assert len(operational) == 184 and operational.cycle_utc.notna().all()
    assert operational.available_utc.lt(operational.purchase_utc).all()
    assert lineage.purchase_utc.lt(lineage.posted_utc).all()
    assert lineage.query("arm=='no_weather'").cycle_utc.isna().all()
    error = (
        (
            summary.sum_daily_cost_usd.astype(float)
            - summary.ledger_cost_usd.astype(float)
        )
        .abs()
        .max()
    )
    assert error < 1e-7
    lineage.to_csv(out / "lineage.csv", index=False)
    summary.to_csv(out / "graph_summary.csv", index=False)
    count_bills = write_triples(out / "revisions.nt.gz", revision_triples(db))
    count_hours = write_triples(out / "hourly.nt.gz", hourly_triples(db))
    totals = verify_details(out)
    totals.to_csv(out / "revision_summary.csv", index=False)
    return dict(
        rdf_triples=len(restored),
        revision_triples=count_bills,
        hourly_triples=count_hours,
        decision_paths=len(lineage),
        forecasts_with_verified_cycles=len(operational),
        sparql_queries=3,
        linked_monthly_ledgers=len(summary),
        graph_max_reconciliation_error_usd=float(error),
    )


def revision_triples(db):
    """Historical postings and all customer versions for the local cohort."""

    def suffix(month, arm, allowance, v):
        return f"{arm}/{month}/{round(allowance * 100)}/v{v}"

    for m, a, v, allowance, watermark, cost, gross, rebate, margin in db.execute(
        "SELECT * FROM postings ORDER BY month,arm,version,allowance"
    ):
        uri = E["posting/" + suffix(m, a, allowance, v)]
        yield uri, RDF.type, E.PostingVersion
        for k, x in (
            ("month", Literal(m)),
            ("arm", Literal(a)),
            ("allowance", money(allowance)),
            ("ledgerVersion", Literal(v)),
            ("watermarkUTC", stamp(watermark)),
            ("costUSD", money(cost)),
            ("grossUSD", money(gross)),
            ("rebateUSD", money(rebate)),
            ("marginUSD", money(margin)),
        ):
            yield uri, E[k], x
        if v > 1:
            yield (
                uri,
                PROV.wasRevisionOf,
                E["posting/" + suffix(m, a, allowance, v - 1)],
            )
        if allowance == 0.02:
            yield uri, PROV.specializationOf, E[f"ledger/{a}/{m}"]
    for m, a, allowance, v, home, gross, ref, rebate, net in db.execute(
        "SELECT * FROM customers ORDER BY month,arm,version,allowance,customer"
    ):
        tag = suffix(m, a, allowance, v)
        uri = E[f"bill/{tag}/{home}"]
        yield uri, RDF.type, E.ProtectedBill
        yield uri, E.posting, E["posting/" + tag]
        yield uri, E.household, E[f"resstock/{home}"]
        for k, x in (
            ("grossUSD", gross),
            ("referenceUSD", ref),
            ("netUSD", net),
            ("rebateUSD", rebate),
        ):
            yield uri, E[k], money(x)
        if v > 1:
            yield (
                uri,
                PROV.wasRevisionOf,
                E[f"bill/{suffix(m, a, allowance, v - 1)}/{home}"],
            )


def hourly_triples(db):
    """Final physical intervals. Unsettled provisional hours remain in the journal."""
    rows = db.execute("""SELECT f.h,f.arm,p.date,f.kwh,f.cost,m.offset,vm.version,vr.version
         FROM fact f JOIN plan p USING(h,arm) JOIN meter m USING(h,arm)
         JOIN latest vm ON vm.kind='meter' AND vm.arm=f.arm AND vm.k=CAST(f.h AS TEXT)
         JOIN latest vr ON vr.kind='rt_price' AND vr.arm='' AND vr.k=CAST(f.h AS TEXT)
         ORDER BY f.h,f.arm""")
    for h, arm, day, kwh, cost, offset, meter_version, price_version in rows:
        uri = E[f"hour/{arm}/{h}"]
        yield E[f"settlement/{arm}/{day}"], PROV.wasDerivedFrom, uri
        yield uri, RDF.type, E.HourlySettlement
        yield uri, E.intervalStartUTC, stamp(h)
        yield uri, E.deliveredKWh, money(kwh)
        yield uri, E.costUSD, money(cost)
        yield uri, E.meterOffset, Literal(offset)
        yield uri, E.meterVersion, Literal(meter_version)
        yield uri, E.priceVersion, Literal(price_version)


def write_triples(path, triples):
    """Serialize one triple at a time without a full household-hour graph."""
    count = 0
    with (
        path.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as stream,
    ):
        for s, p, o in triples:
            stream.write(f"{s.n3()} {p.n3()} {o.n3()} .\n".encode("utf8"))
            count += 1
    return count


def verify_details(out):
    # Parse only one compact output at a time. The local evidence graph
    # concerns 100 homes. The repeated-row benchmark never enters it.
    bills = Graph()
    with gzip.open(out / "revisions.nt.gz", "rb") as stream:
        bills.parse(stream, format="nt")
    totals = query(bills, "revision_lineage")
    expected = pd.read_csv(out / "posting_versions.csv")
    prior = pd.read_parquet(out / "customer_versions.parquet")
    if (
        len(totals) != len(expected)
        or int(totals.bills.sum()) != len(prior)
        or len(list(bills.triples((None, PROV.wasRevisionOf, None))))
        != int((prior.version > 1).sum() + (expected.version > 1).sum())
    ):
        raise ValueError("Incomplete revision graph")
    del bills
    for k in ("allowance", "rebate_usd", "net_usd"):
        totals[k] = totals[k].astype(float)
    joined = totals.merge(
        expected,
        on=["month", "arm", "version", "allowance"],
        validate="one_to_one",
        how="outer",
    )
    np.testing.assert_allclose(
        joined.net_usd, joined.margin + joined.cost, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(joined.rebate_usd, joined.rebate, rtol=0, atol=1e-7)
    from .stream_journal import day_hours

    hours = Graph()
    with gzip.open(out / "hourly.nt.gz", "rb") as stream:
        hours.parse(stream, format="nt")
    daily = pd.read_csv(out / "lineage.csv")
    count = 0
    for row in daily.itertuples():
        group = list(
            hours.objects(E[f"settlement/{row.arm}/{row.date}"], PROV.wasDerivedFrom)
        )
        cost = sum(float(hours.value(h, E.costUSD)) for h in group)
        if len(group) != len(day_hours(row.date)[0]) or abs(cost - row.cost_usd) > 1e-7:
            raise ValueError("Hourly RDF does not reconcile to daily settlement")
        count += len(group)
    if count != 8834 or count != len(set(hours.subjects(RDF.type, E.HourlySettlement))):
        raise ValueError("Incomplete interval graph")
    return totals
