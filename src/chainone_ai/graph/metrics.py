"""기업별 공급망 지표."""

import networkx as nx
import pandas as pd


def graph_metrics(g: nx.MultiDiGraph) -> pd.DataFrame:
    simple = nx.DiGraph(g)
    pr = nx.pagerank(simple) if simple.number_of_nodes() else {}
    rows = []
    for n in simple.nodes:
        rows.append(
            {
                "corp_code": n,
                "n_customers": simple.out_degree(n),
                "n_suppliers": simple.in_degree(n),
                "pagerank": pr.get(n, 0.0),
            }
        )
    return pd.DataFrame(rows)
