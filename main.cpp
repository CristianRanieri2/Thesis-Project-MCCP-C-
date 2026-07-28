// MCCPSolver.cpp
//
// Porting in C++ (da Java) di un'implementazione basata su Variable
// Neighborhood Search (VNS) per una variante PESATA del Minimum Color s-t
// Cut Problem (MCstCP), a partire dall'Algoritmo 1 (algoritmo generale)
// descritto in:
// "New algorithms for the Minimum Coloring Cut Problem" (Bordini & Protti, 2017).
//
// DIFFERENZE RISPETTO AL PROBLEMA ORIGINALE DEL PAPER (MCCP)
// ------------------------------------------------------------------
// 1) Nel paper l'obiettivo e' disconnettere l'INTERO grafo con il minor
//    numero di colori. Qui invece si vogliono separare due nodi specifici,
//    sorgente s e destinazione t (variante MCstCP, gia' citata nel paper
//    in Introduzione come "Minimum Color s-t Cut Problem", Coudert et al. 2007).
//    "Feasible" quindi non significa piu' "il grafo e' disconnesso", ma
//    "s e t si trovano in componenti diverse".
// 2) Ogni colore ha un COSTO di utilizzo (colorCost[c]). L'obiettivo non e'
//    piu' minimizzare il NUMERO di colori nel taglio, ma il COSTO TOTALE
//    dei colori scelti per il taglio che separa s da t.
//
// Come nel paper, si segue la strategia "duale": invece di cercare
// direttamente l'insieme di colori da rimuovere (il taglio), si cerca
// l'insieme di colori da MANTENERE (bestS) che:
//   - lascia s e t in componenti diverse (feasible),
//   - massimizza il PESO totale (somma dei costi) dei colori mantenuti.
// Il taglio finale e' C \ bestS, e il suo costo e' costoTotale(C) - peso(bestS).
//
// ADATTAMENTO DELLE SUBROUTINE (Generate-Initial-Solution, New-Solution,
// Local-Search)
// ------------------------------------------------------------------
// Nel paper si sceglie il colore c che MASSIMIZZA Number-of-Components
// fra TUTTI i candidati, e solo DOPO si verifica la feasibility. Con un
// costo arbitrario questa correlazione non esiste, quindi qui la selezione
// del prossimo colore e' ristretta FIN DA SUBITO ai soli candidati che
// mantengono la feasibility, e fra questi si sceglie quello di costo
// massimo (greedy) o lo si estrae con la funzione di Boltzmann sui costi
// (probabilistico). Shake/Fix restano strutturalmente invariati.
//
// ESTENSIONE: archi con uno o piu' colori (multi-color / "label set")
// ------------------------------------------------------------------
// Ogni arco puo' avere un INSIEME di colori invece di uno solo. Un arco e'
// presente nel sottografo indotto da un insieme mantenuto C' se e solo se
// TUTTI i suoi colori appartengono a C' (semantica SRLG-like).
//
// Compilazione: g++ -std=c++17 -O2 -o MCCPSolver MCCPSolver.cpp

#include <iostream>
#include <sstream>
#include <vector>
#include <set>
#include <unordered_set>
#include <algorithm>
#include <random>
#include <chrono>
#include <numeric>
#include <stdexcept>
#include <queue>
#include <string>

// ---------- utilita' generiche su set<int> ----------

static bool containsAll(const std::set<int>& container, const std::set<int>& subset) {
    for (int x : subset) {
        if (container.find(x) == container.end()) return false;
    }
    return true;
}

static bool isDisjoint(const std::set<int>& a, const std::set<int>& b) {
    for (int x : a) {
        if (b.find(x) != b.end()) return false;
    }
    return true;
}

static std::set<int> setDiff(const std::set<int>& a, const std::set<int>& b) {
    std::set<int> result;
    for (int x : a) {
        if (b.find(x) == b.end()) result.insert(x);
    }
    return result;
}

static std::string toString(const std::set<int>& s) {
    std::ostringstream oss;
    oss << "[";
    bool first = true;
    for (int x : s) {
        if (!first) oss << ", ";
        oss << x;
        first = false;
    }
    oss << "]";
    return oss.str();
}

// ---------- millisecondi trascorsi da un punto di partenza ----------

using Clock = std::chrono::steady_clock;

static long long elapsedMillis(const Clock::time_point& start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

// ---------- Rappresentazione del grafo ----------

struct Edge {
    int u, v;
    std::set<int> colors;

    // Arco con uno o piu' colori: Edge(u, v, {c1, c2, ...})
    Edge(int u_, int v_, std::set<int> colors_) : u(u_), v(v_), colors(std::move(colors_)) {}

    // Comodo per archi monocolore: Edge(u, v, c)
    Edge(int u_, int v_, int color) : u(u_), v(v_), colors{color} {}
};

// ---------- Union-Find (disjoint-set) con path compression e union by rank ----------

class UnionFind {
public:
    explicit UnionFind(int n) : parent(n), rank_(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]]; // path compression
            x = parent[x];
        }
        return x;
    }

    void unite(int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra == rb) return;
        if (rank_[ra] < rank_[rb]) std::swap(ra, rb);
        parent[rb] = ra;
        if (rank_[ra] == rank_[rb]) rank_[ra]++;
    }

private:
    std::vector<int> parent;
    std::vector<int> rank_;
};

// ---------- Risultato restituito da solve() / solveProbabilistic() / bruteForceOptimal() ----------

struct MCCPResult {
    double cutCost = 0.0;
    int cutSize = 0;
    std::set<int> cutColors;
    std::set<int> keptColors;
    long long timeToBestMs = 0; // tempo fino all'ULTIMO miglioramento di bestS ("time-to-best")
    long long totalTimeMs = 0;  // tempo TOTALE di esecuzione del metodo

    MCCPResult() = default;

    MCCPResult(std::set<int> cutColors_, std::set<int> keptColors_, double cutCost_,
               long long timeToBestMs_, long long totalTimeMs_)
        : cutCost(cutCost_), cutSize((int) cutColors_.size()),
          cutColors(std::move(cutColors_)), keptColors(std::move(keptColors_)),
          timeToBestMs(timeToBestMs_), totalTimeMs(totalTimeMs_) {}

    std::string toString() const {
        std::ostringstream oss;
        oss << "costo del taglio = " << cutCost << ", colori nel taglio = " << ::toString(cutColors)
            << " (" << cutSize << " colori; colori mantenuti: " << ::toString(keptColors) << ")"
            << "\n [time-to-best = " << timeToBestMs << " ms, tempo totale = " << totalTimeMs << " ms]";
        return oss.str();
    }
};

// ---------- Livello di densita' degli archi (come il parametro d del paper, Sezione 3) ----------

enum class Density { LOW, MEDIUM, HIGH };

static double densityValue(Density d) {
    switch (d) {
        case Density::LOW: return 0.2;
        case Density::MEDIUM: return 0.5;
        case Density::HIGH: return 0.8;
    }
    return 0.5;
}

static std::string densityName(Density d) {
    switch (d) {
        case Density::LOW: return "LOW";
        case Density::MEDIUM: return "MEDIUM";
        case Density::HIGH: return "HIGH";
    }
    return "?";
}

// ---------- MCCPSolver ----------

class MCCPSolver {
public:
    // @param numNodes   numero di nodi del grafo (indicizzati da 0 a numNodes-1)
    // @param edges      lista degli archi (ognuno con uno o piu' colori)
    // @param numColors  numero totale di colori (indicizzati da 0 a numColors-1)
    // @param colorCost  costo di utilizzo di ciascun colore, colorCost[c] per il colore c
    // @param sourceNode nodo sorgente (s) da separare dal nodo destinazione
    // @param targetNode nodo destinazione (t) da separare dal nodo sorgente
    MCCPSolver(int numNodes_, std::vector<Edge> edges_, int numColors_,
               std::vector<double> colorCost_, int sourceNode, int targetNode)
        : numNodes(numNodes_), edges(std::move(edges_)), numColors(numColors_),
          colorCost(std::move(colorCost_)), s(sourceNode), t(targetNode) {
        if ((int) colorCost.size() != numColors) {
            throw std::invalid_argument("colorCost deve avere esattamente numColors elementi");
        }
        if (sourceNode < 0 || sourceNode >= numNodes || targetNode < 0 || targetNode >= numNodes) {
            throw std::invalid_argument("sourceNode/targetNode fuori dal range dei nodi");
        }
        if (sourceNode == targetNode) {
            throw std::invalid_argument("sourceNode e targetNode devono essere due nodi distinti");
        }
    }

    // ---------- getter ----------

    int getNumNodes() const { return numNodes; }
    int getNumEdges() const { return (int) edges.size(); }
    int getNumColors() const { return numColors; }
    const std::vector<double>& getColorCost() const { return colorCost; }
    int getSourceNode() const { return s; }
    int getTargetNode() const { return t; }

    // Restituisce true se i nodi a e b appartengono alla stessa componente
    // connessa del sottografo indotto dai colori in colorSet.
    bool connected(int a, int b, const std::set<int>& colorSet) const {
        UnionFind uf(numNodes);
        for (const Edge& e : edges) {
            if (containsAll(colorSet, e.colors)) {
                uf.unite(e.u, e.v);
            }
        }
        return uf.find(a) == uf.find(b);
    }

    // Una soluzione C' (insieme di colori mantenuti) e' "feasible" se
    // mantenendo solo quei colori, s e t risultano in componenti diverse.
    bool isFeasible(const std::set<int>& colorSet) const {
        return !connected(s, t, colorSet);
    }

    // Peso (somma dei costi) di un insieme di colori.
    double weight(const std::set<int>& colorSet) const {
        double total = 0.0;
        for (int c : colorSet) total += colorCost[c];
        return total;
    }

    // ---------- 2.1 Generate-Initial-Solution (greedy, adattata dall'Algoritmo 2) ----------

    std::set<int> generateInitialSolutionGreedy() const {
        std::set<int> bestS;
        bool progressed = true;
        while (progressed) {
            std::set<int> remaining = setDiff(allColors(), bestS);
            progressed = tryAddBestFeasibleColor(bestS, remaining);
        }
        return bestS;
    }

    // ---------- 2.2 New-Solution (greedy, adattata dall'Algoritmo 4) ----------

    std::set<int> newSolutionGreedy(const std::set<int>& bestS) const {
        std::set<int> sSol;

        bool progressed = true;
        while (isFeasible(sSol) && !setDiff(bestS, sSol).empty() && progressed) {
            progressed = tryAddBestFeasibleColor(sSol, setDiff(bestS, sSol));
        }

        progressed = true;
        while (isFeasible(sSol) && progressed) {
            progressed = tryAddBestFeasibleColor(sSol, setDiff(bestS, sSol));
        }

        return sSol;
    }

    // ---------- 2.3 Shake (Algoritmo 6, invariato) ----------

    void shake(std::set<int>& sPrime, int k, const std::set<int>& currentS, std::mt19937_64& rnd) const {
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        for (int i = 0; i < k; i++) {
            double delta = unit(rnd);
            if (delta < 0.5 && !sPrime.empty()) {
                std::vector<int> intersection;
                for (int c : sPrime) if (currentS.count(c)) intersection.push_back(c);
                if (!intersection.empty()) {
                    std::uniform_int_distribution<int> pick(0, (int) intersection.size() - 1);
                    sPrime.erase(intersection[pick(rnd)]);
                }
            } else {
                std::vector<int> candidates;
                for (int c = 0; c < numColors; c++) {
                    if (!currentS.count(c) && !sPrime.count(c)) candidates.push_back(c);
                }
                if (!candidates.empty()) {
                    std::uniform_int_distribution<int> pick(0, (int) candidates.size() - 1);
                    sPrime.insert(candidates[pick(rnd)]);
                }
            }
        }
    }

    // ---------- 2.4 Fix (Algoritmo 7, adattato) ----------

    void fix(std::set<int>& sPrime, std::mt19937_64& rnd) const {
        while (!isFeasible(sPrime)) {
            if (sPrime.empty()) break;
            std::vector<int> list(sPrime.begin(), sPrime.end());
            std::uniform_int_distribution<int> pick(0, (int) list.size() - 1);
            sPrime.erase(list[pick(rnd)]);
        }
    }

    // ---------- 2.5 Local-Search (greedy, adattata dall'Algoritmo 8) ----------

    void localSearchGreedy(std::set<int>& sPrime) const {
        while (isFeasible(sPrime)) {
            std::set<int> complement = setDiff(allColors(), sPrime);
            if (!tryAddBestFeasibleColor(sPrime, complement)) break;
        }
    }

    // ---------- 2.1 Generate-Initial-Solution (probabilistica, adattata dall'Algoritmo 3) ----------

    std::set<int> generateInitialSolutionProbabilistic(std::mt19937_64& rnd) const {
        std::set<int> bestS;
        std::set<int> remaining = allColors();

        bool endLoop = false;
        while (!endLoop) {
            auto chosen = pickProbabilistic(bestS, remaining, rnd);
            if (chosen.has_value()) {
                bestS.insert(*chosen);
                remaining.erase(*chosen);
            } else {
                endLoop = true;
            }
        }
        return bestS;
    }

    // ---------- 2.2 New-Solution (probabilistica, adattata dall'Algoritmo 5) ----------

    std::set<int> newSolutionProbabilistic(const std::set<int>& bestS, std::mt19937_64& rnd) const {
        std::set<int> sSol;

        bool progressed = true;
        while (isFeasible(sSol) && !setDiff(bestS, sSol).empty() && progressed) {
            auto chosen = pickProbabilistic(sSol, setDiff(bestS, sSol), rnd);
            if (chosen.has_value()) sSol.insert(*chosen);
            else progressed = false;
        }

        progressed = true;
        while (isFeasible(sSol) && progressed) {
            auto chosen = pickProbabilistic(sSol, setDiff(bestS, sSol), rnd);
            if (chosen.has_value()) sSol.insert(*chosen);
            else progressed = false;
        }

        return sSol;
    }

    // ---------- 2.5 Local-Search (probabilistica, adattata dall'Algoritmo 9) ----------

    void localSearchProbabilistic(std::set<int>& sPrime, std::mt19937_64& rnd) const {
        while (isFeasible(sPrime)) {
            std::set<int> complement = setDiff(allColors(), sPrime);
            auto chosen = pickProbabilistic(sPrime, complement, rnd);
            if (chosen.has_value()) sPrime.insert(*chosen);
            else break;
        }
    }

    // ---------- Algoritmo 1: General algorithm (VNS-Greedy) ----------

    MCCPResult solve(long long maxRunningTimeMillis) const {
        std::random_device rd;
        std::mt19937_64 rnd(rd());
        auto startTime = Clock::now();

        std::set<int> bestS = generateInitialSolutionGreedy();
        int maxNeighborhood = numColors - (int) bestS.size();
        long long timeToBestMs = elapsedMillis(startTime); // prima soluzione trovata

        do {
            std::set<int> sSol = newSolutionGreedy(bestS);

            while (weight(sSol) > weight(bestS)) {
                bestS = sSol;
                maxNeighborhood = numColors - (int) bestS.size();
                timeToBestMs = elapsedMillis(startTime);
                sSol = newSolutionGreedy(bestS);
            }

            int k = 1;

            while (k < maxNeighborhood) {
                std::set<int> sPrime = sSol;
                shake(sPrime, k, sSol, rnd);

                if (!isFeasible(sPrime)) {
                    fix(sPrime, rnd);
                }

                localSearchGreedy(sPrime);

                if (weight(sPrime) > weight(sSol)) {
                    sSol = sPrime;
                    k = 1;
                } else {
                    k++;
                }

                if (elapsedMillis(startTime) > maxRunningTimeMillis) break;
            }

            if (weight(sSol) > weight(bestS)) {
                bestS = sSol;
                maxNeighborhood = numColors - (int) bestS.size();
                timeToBestMs = elapsedMillis(startTime);
            }

        } while (elapsedMillis(startTime) <= maxRunningTimeMillis);

        long long totalTimeMs = elapsedMillis(startTime);
        return buildResult(bestS, timeToBestMs, totalTimeMs);
    }

    // ---------- Algoritmo 1: General algorithm (VNS-Probabilistic) ----------

    MCCPResult solveProbabilistic(long long maxRunningTimeMillis) const {
        std::random_device rd;
        std::mt19937_64 rnd(rd());
        auto startTime = Clock::now();

        std::set<int> bestS = generateInitialSolutionProbabilistic(rnd);
        int maxNeighborhood = numColors - (int) bestS.size();
        long long timeToBestMs = elapsedMillis(startTime);

        do {
            std::set<int> sSol = newSolutionProbabilistic(bestS, rnd);

            while (weight(sSol) > weight(bestS)) {
                bestS = sSol;
                maxNeighborhood = numColors - (int) bestS.size();
                timeToBestMs = elapsedMillis(startTime);
                sSol = newSolutionProbabilistic(bestS, rnd);
            }

            int k = 1;

            while (k < maxNeighborhood) {
                std::set<int> sPrime = sSol;
                shake(sPrime, k, sSol, rnd);

                if (!isFeasible(sPrime)) {
                    fix(sPrime, rnd);
                }

                localSearchProbabilistic(sPrime, rnd);

                if (weight(sPrime) > weight(sSol)) {
                    sSol = sPrime;
                    k = 1;
                } else {
                    k++;
                }

                if (elapsedMillis(startTime) > maxRunningTimeMillis) break;
            }

            if (weight(sSol) > weight(bestS)) {
                bestS = sSol;
                maxNeighborhood = numColors - (int) bestS.size();
                timeToBestMs = elapsedMillis(startTime);
            }

        } while (elapsedMillis(startTime) <= maxRunningTimeMillis);

        long long totalTimeMs = elapsedMillis(startTime);
        return buildResult(bestS, timeToBestMs, totalTimeMs);
    }


    // ---------- Verificatore indipendente della soluzione (rimozione archi + BFS) ----------
    //
    // Verifica la correttezza di una soluzione in modo del tutto indipendente
    // dalla logica interna del solver (non usa Union-Find/isFeasible): dato
    // l'insieme di colori scelti come taglio (cutColors), costruisce il
    // sottografo eliminando TUTTI gli archi che hanno almeno uno di quei
    // colori, poi esegue una BFS a partire dal nodo sorgente s. Se la BFS
    // NON riesce a raggiungere t, il taglio e' valido.
    bool verifyCutWithBFS(const std::set<int>& cutColors, bool verbose) const {
        std::vector<std::vector<int>> adjacency(numNodes);

        for (const Edge& e : edges) {
            if (isDisjoint(e.colors, cutColors)) {
                adjacency[e.u].push_back(e.v);
                adjacency[e.v].push_back(e.u);
            }
        }

        std::vector<bool> visited(numNodes, false);
        std::queue<int> q;
        std::vector<int> visitOrder;

        visited[s] = true;
        q.push(s);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            visitOrder.push_back(u);
            for (int v : adjacency[u]) {
                if (!visited[v]) {
                    visited[v] = true;
                    q.push(v);
                }
            }
        }

        bool tRaggiunto = visited[t];
        bool valida = !tRaggiunto;

        if (verbose) {
            if (numNodes <= 60) {
                std::cout << "  Nodi raggiunti dalla BFS a partire da s=" << s << ": "
                          << visitOrder.size() << "/" << numNodes << " -> [";
                for (size_t i = 0; i < visitOrder.size(); i++) {
                    if (i) std::cout << ", ";
                    std::cout << visitOrder[i];
                }
                std::cout << "]\n";
            } else {
                std::cout << "  Nodi raggiunti dalla BFS a partire da s=" << s << ": "
                          << visitOrder.size() << "/" << numNodes << "\n";
            }
            std::cout << "Esito della soluzione: " << (valida ? "VALIDA" : "NON VALIDA") << "\n";
        }

        return valida;
    }

private:
    int numNodes;
    std::vector<Edge> edges;
    int numColors;              // colori numerati da 0 a numColors-1
    std::vector<double> colorCost; // costo di utilizzo di ciascun colore
    int s;                       // nodo sorgente
    int t;                       // nodo destinazione

    std::set<int> allColors() const {
        std::set<int> all;
        for (int c = 0; c < numColors; c++) all.insert(c);
        return all;
    }

    MCCPResult buildResult(const std::set<int>& bestS, long long timeToBestMs, long long totalTimeMs) const {
        std::set<int> cutColors = setDiff(allColors(), bestS);
        double cutCost = weight(cutColors);
        return MCCPResult(cutColors, bestS, cutCost, timeToBestMs, totalTimeMs);
    }

    // ---------- Selezione greedy del miglior candidato feasible ----------

    bool tryAddBestFeasibleColor(std::set<int>& base, const std::set<int>& candidatePool) const {
        int bestColor = -1;
        double bestCost = -std::numeric_limits<double>::infinity();

        for (int c : candidatePool) {
            std::set<int> candidate = base;
            candidate.insert(c);
            if (isFeasible(candidate) && colorCost[c] > bestCost) {
                bestCost = colorCost[c];
                bestColor = c;
            }
        }

        if (bestColor == -1) return false;
        base.insert(bestColor);
        return true;
    }

    // ---------- Funzione di Boltzmann (usata dalle versioni probabilistiche) ----------

    static constexpr double TEMPERATURE = 1.0;

    std::optional<int> pickProbabilistic(const std::set<int>& base, const std::set<int>& candidatePool,
                                          std::mt19937_64& rnd) const {
        if (candidatePool.empty()) return std::nullopt;

        double maxCost = -std::numeric_limits<double>::infinity();
        for (int c : candidatePool) {
            if (colorCost[c] > maxCost) maxCost = colorCost[c];
        }

        std::vector<int> feasibleCandidates;
        std::vector<double> weights;
        double totalWeight = 0.0;

        for (int c : candidatePool) {
            std::set<int> candidate = base;
            candidate.insert(c);
            if (isFeasible(candidate)) {
                double delta = colorCost[c] - maxCost; // <= 0
                double w = std::exp(delta / TEMPERATURE);
                feasibleCandidates.push_back(c);
                weights.push_back(w);
                totalWeight += w;
            }
        }

        if (feasibleCandidates.empty()) return std::nullopt;

        std::uniform_real_distribution<double> unit(0.0, 1.0);
        double r = unit(rnd) * totalWeight;
        double cumulative = 0.0;
        for (size_t i = 0; i < feasibleCandidates.size(); i++) {
            cumulative += weights[i];
            if (r <= cumulative) return feasibleCandidates[i];
        }
        return feasibleCandidates.back(); // sicurezza per arrotondamenti
    }
};

// ---------- Generatore di grafi/istanze casuali ----------

// Genera un grafo casuale ma CONNESSO: prima uno spanning tree casuale
// (che garantisce la connettivita' complessiva), poi archi aggiuntivi fino
// a raggiungere circa density * numNodes * (numNodes-1) / 2 archi totali
// (compresi quelli dello spanning tree), ciascuno con probabilita'
// multiColorProb di avere un secondo colore (arco multi-colore).
static std::vector<Edge> generateRandomGraph(int numNodes, int numColors, double density,
                                              double multiColorProb, std::mt19937_64& rnd) {
    std::vector<Edge> edges;

    std::vector<int> order(numNodes);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rnd);

    for (int i = 1; i < numNodes; i++) {
        std::uniform_int_distribution<int> pickPrev(0, i - 1);
        std::uniform_int_distribution<int> pickColor(0, numColors - 1);
        int u = order[i];
        int v = order[pickPrev(rnd)];
        int color = pickColor(rnd);
        edges.emplace_back(u, v, color);
    }

    long long targetTotalEdges = (long long) std::llround(density * numNodes * (numNodes - 1) / 2.0);
    long long numExtraEdges = std::max(0LL, targetTotalEdges - (numNodes - 1));

    std::uniform_int_distribution<int> pickNode(0, numNodes - 1);
    std::uniform_int_distribution<int> pickColor(0, numColors - 1);
    std::uniform_real_distribution<double> unit(0.0, 1.0);

    for (long long i = 0; i < numExtraEdges; i++) {
        int u = pickNode(rnd);
        int v = pickNode(rnd);
        if (u == v) continue;
        int color1 = pickColor(rnd);
        if (unit(rnd) < multiColorProb && numColors > 1) {
            int color2;
            do { color2 = pickColor(rnd); } while (color2 == color1);
            edges.emplace_back(u, v, std::set<int>{color1, color2});
        } else {
            edges.emplace_back(u, v, color1);
        }
    }
    return edges;
}

// Come generateRandomInstance(...), ma con un seed esplicito per la riproducibilita'.
static MCCPSolver generateRandomInstance(int numNodes, int numColors, Density density,
                                          double multiColorProb, unsigned long long seed) {
    if (numNodes < 2) {
        throw std::invalid_argument("numNodes deve essere almeno 2 per avere s e t distinti");
    }

    std::mt19937_64 rnd(seed);

    std::vector<Edge> edges = generateRandomGraph(numNodes, numColors, densityValue(density), multiColorProb, rnd);

    std::vector<double> colorCost(numColors);
    std::uniform_int_distribution<int> costDist(0, 49);
    for (int c = 0; c < numColors; c++) {
        colorCost[c] = 1 + costDist(rnd); // costo intero fra 1 e 50
    }

    std::uniform_int_distribution<int> pickNode(0, numNodes - 1);
    int sourceNode = pickNode(rnd);
    int targetNode;
    do {
        targetNode = pickNode(rnd);
    } while (targetNode == sourceNode);

    std::cout << "(istanza generata con seed=" << seed << ", densita'=" << densityName(density)
              << " (" << densityValue(density) << "), per riprodurla esattamente passare questo seed "
              << "a generateRandomInstance(..., seed))\n";

    return MCCPSolver(numNodes, std::move(edges), numColors, std::move(colorCost), sourceNode, targetNode);
}

// FUNZIONE UNICA per generare un'istanza completamente casuale del problema:
// grafo (spanning tree + archi extra fino a raggiungere la densita' richiesta,
// alcuni multi-colore secondo multiColorProb), costo di ciascun colore, e nodi
// sorgente/destinazione s,t — tutto scelto casualmente.
//
// Il seed usato internamente e' diverso ad ogni chiamata (basato
// sull'orologio ad alta risoluzione), quindi due chiamate consecutive con
// GLI STESSI parametri producono comunque istanze diverse. Per riprodurre
// esattamente un'istanza gia' generata (es. per debug), usare l'overload
// che accetta un seed esplicito.
static MCCPSolver generateRandomInstance(int numNodes, int numColors, Density density, double multiColorProb) {
    unsigned long long seed = (unsigned long long) Clock::now().time_since_epoch().count();
    return generateRandomInstance(numNodes, numColors, density, multiColorProb, seed);
}

// FUNZIONE UNICA per eseguire tutti gli algoritmi disponibili (VNS-Greedy e
// VNS-Probabilistic) su un'istanza gia' costruita, stampando risultati,
// tempi di esecuzione e l'esito della verifica indipendente
// (verifyCutWithBFS) per ciascun risultato.
static void runAllAlgorithms(const std::string& title, const MCCPSolver& solver, long long maxRunningTimeMillis) {
    std::cout << "[" << title << "] " << solver.getNumNodes() << " nodi, " << solver.getNumEdges()
              << " archi, " << solver.getNumColors() << " colori, s=" << solver.getSourceNode()
              << ", t=" << solver.getTargetNode() << "\n";

    std::cout << "Costi dei colori: [";
    const auto& costs = solver.getColorCost();
    for (size_t i = 0; i < costs.size(); i++) {
        if (i) std::cout << ", ";
        std::cout << costs[i];
    }
    std::cout << "]\n\n";

    MCCPResult resultGreedy = solver.solve(maxRunningTimeMillis);
    std::cout << "VNS-Greedy        -> " << resultGreedy.toString() << "\n";
    solver.verifyCutWithBFS(resultGreedy.cutColors, true);

    MCCPResult resultProbabilistic = solver.solveProbabilistic(maxRunningTimeMillis);
    std::cout << "VNS-Probabilistic -> " << resultProbabilistic.toString() << "\n";
    solver.verifyCutWithBFS(resultProbabilistic.cutColors, true);
}

// ---------- esempio di utilizzo ----------

int main() {
    for (int i = 0; i < 10; i++) {
        std::cout << "######################################################################################################################\n";
        std::cout << "Numero iterazione:" << i << "\n";
        MCCPSolver grande = generateRandomInstance(500, 125, Density::HIGH, 0.10);
        runAllAlgorithms("Istanza casuale grande (densita' alta)", grande, 200000);
        std::cout << "\n";
    }
    return 0;
}