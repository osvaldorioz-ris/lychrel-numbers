// System 2: verificador exacto de invertir-y-sumar (Lychrel) en C++ con pybind11.
//
// - Números como arreglos de dígitos (uint8_t, little-endian): sin GMP ni bignums.
// - Convención: al menos una iteración (11 -> 22 cuenta como 1).
// - Caché de trayectorias:
//     * familias sin palíndromo (p. ej. la del 196): si un número nuevo cae en
//       una de ellas, es un "hijo" y su resultado sale de la trayectoria de la
//       semilla; solo se calculan los pasos que falten al final (casi nunca).
//     * trayectorias que llegan a palíndromo: si un número cae en el paso j en un
//       estado al que le faltaban r pasos, llega en j + r iteraciones.
// - API por lotes que libera el GIL.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;

using Digits = std::vector<uint8_t>;  // dígito menos significativo primero

static Digits parse(const std::string& s) {
    Digits d;
    d.reserve(s.size() + 8);
    for (auto it = s.rbegin(); it != s.rend(); ++it) {
        char c = *it;
        if (c < '0' || c > '9') throw std::invalid_argument("número inválido: '" + s + "'");
        d.push_back(static_cast<uint8_t>(c - '0'));
    }
    while (d.size() > 1 && d.back() == 0) d.pop_back();  // quita ceros a la izquierda
    if (d.empty()) throw std::invalid_argument("número vacío");
    return d;
}

static std::string to_string(const Digits& d) {
    std::string s(d.size(), '0');
    for (size_t i = 0; i < d.size(); ++i) s[d.size() - 1 - i] = static_cast<char>('0' + d[i]);
    return s;
}

// Clave compacta para el caché: los bytes de los dígitos tal cual.
static std::string key(const Digits& d) { return std::string(d.begin(), d.end()); }

static bool is_palindrome(const Digits& d) {
    for (size_t i = 0, j = d.size() - 1; i < j; ++i, --j)
        if (d[i] != d[j]) return false;
    return true;
}

// d <- d + reverso(d), in situ usando un búfer auxiliar.
static void reverse_and_add(Digits& d, Digits& tmp) {
    const size_t n = d.size();
    tmp.resize(n);
    uint8_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        uint8_t s = d[i] + d[n - 1 - i] + carry;
        carry = s >= 10;
        tmp[i] = carry ? s - 10 : s;
    }
    if (carry) tmp.push_back(1);
    d.swap(tmp);
}

struct Resultado {
    std::string n;
    bool palindromo = false;       // llegó a palíndromo dentro del límite
    int iteraciones = -1;          // -1 si es candidato Lychrel
    std::string valor;             // el palíndromo ("" si no llegó)
    bool candidato_lychrel = false;
    int limite = 0;                // límite efectivo usado
    bool por_cache = false;        // se resolvió usando una trayectoria guardada
    std::string familia;           // semilla Lychrel cuya trayectoria alcanzó ("" si es semilla nueva)
    int paso_union = -1;           // paso en que se unió a esa trayectoria
};

// Una "familia" es una trayectoria sin palíndromo ya calculada (p. ej. la del 196).
// Se guarda su último estado para poder extenderla si un hijo necesita más pasos.
struct Familia {
    std::string semilla;
    Digits ultimo;          // estado en el paso paso_ultimo
    int paso_ultimo = 0;
    int paso_pal = -1;      // si al extenderla apareció un palíndromo: su paso y valor
    std::string valor_pal;
};
// Estado en el paso v de la familia f. v puede ser negativo: estados de un hijo
// anteriores a su unión con la trayectoria de la semilla.
struct EntradaLychrel { int f; int v; };
struct EntradaPal { int faltan; std::string palindromo; };

class Verificador {
public:
    Verificador(int limite, bool usar_cache, size_t max_cache)
        : limite_(limite), usar_cache_(usar_cache), max_cache_(max_cache) {
        if (limite < 1) throw std::invalid_argument("limite debe ser >= 1");
    }

    // limite_override <= 0 usa el límite del verificador (verificación rápida si es menor).
    // El resultado es exacto para el límite usado, con o sin caché.
    Resultado verificar(const std::string& s, int limite_override) {
        const int L = limite_override > 0 ? limite_override : limite_;
        Digits d = parse(s), tmp;
        Resultado r;
        r.n = to_string(d);
        r.limite = L;

        std::vector<std::string> tray;  // tray[t] = clave del estado en el paso t
        if (usar_cache_) tray.push_back(key(d));

        for (int k = 1; k <= L; ++k) {
            reverse_and_add(d, tmp);
            if (is_palindrome(d)) {
                r.palindromo = true; r.iteraciones = k; r.valor = to_string(d);
                if (usar_cache_) guardar_pal(tray, k, r.valor);
                return r;
            }
            if (!usar_cache_) continue;
            std::string kk = key(d);

            auto itp = pal_.find(kk);
            if (itp != pal_.end() && k + itp->second.faltan <= L) {
                r.palindromo = true; r.iteraciones = k + itp->second.faltan;
                r.valor = itp->second.palindromo; r.por_cache = true;
                guardar_pal(tray, r.iteraciones, r.valor);
                return r;
            }

            auto itl = lyc_.find(kk);
            if (itl != lyc_.end()) {
                const int f = itl->second.f, v = itl->second.v;
                // Desde aquí la trayectoria es la de la familia: el paso L nuestro
                // corresponde al paso v + (L - k) de la familia.
                const int objetivo = v + (L - k);
                extender(f, objetivo);
                const Familia& fam = fams_[f];
                r.por_cache = true;
                r.paso_union = k;
                if (fam.paso_pal >= 0 && fam.paso_pal <= objetivo) {
                    r.palindromo = true; r.iteraciones = k + (fam.paso_pal - v); r.valor = fam.valor_pal;
                    guardar_pal(tray, r.iteraciones, r.valor);
                } else {
                    r.candidato_lychrel = true;
                    r.familia = fam.semilla;
                    for (size_t t = 0; t < tray.size() && hay_lugar(); ++t)
                        lyc_.emplace(tray[t], EntradaLychrel{f, v - k + static_cast<int>(t)});
                }
                return r;
            }
            tray.push_back(std::move(kk));
        }
        // Sin palíndromo en L pasos: nueva familia (semilla según lo visto por el caché).
        r.candidato_lychrel = true;
        if (usar_cache_) {
            const int f = static_cast<int>(fams_.size());
            fams_.push_back(Familia{r.n, d, L, -1, ""});
            for (size_t t = 0; t < tray.size() && hay_lugar(); ++t)
                lyc_.emplace(tray[t], EntradaLychrel{f, static_cast<int>(t)});
        }
        return r;
    }

    std::vector<Resultado> verificar_lote(const std::vector<std::string>& ns, int limite_override) {
        std::vector<Resultado> out;
        out.reserve(ns.size());
        for (const auto& s : ns) out.push_back(verificar(s, limite_override));
        return out;
    }

    void limpiar_cache() { pal_.clear(); lyc_.clear(); fams_.clear(); }
    size_t tam_cache() const { return pal_.size() + lyc_.size(); }
    size_t num_familias() const { return fams_.size(); }
    int limite() const { return limite_; }

private:
    bool hay_lugar() const { return pal_.size() + lyc_.size() < max_cache_; }

    // Calcula la familia f hasta el paso `objetivo` (o hasta encontrar palíndromo).
    void extender(int f, int objetivo) {
        Familia& fam = fams_[f];
        Digits tmp;
        while (fam.paso_pal < 0 && fam.paso_ultimo < objetivo) {
            reverse_and_add(fam.ultimo, tmp);
            ++fam.paso_ultimo;
            if (is_palindrome(fam.ultimo)) {
                fam.paso_pal = fam.paso_ultimo;
                fam.valor_pal = to_string(fam.ultimo);
            } else if (hay_lugar()) {
                lyc_.emplace(key(fam.ultimo), EntradaLychrel{f, fam.paso_ultimo});
            }
        }
    }

    // tray[t] es el estado del paso t; la trayectoria llega a palíndromo en el paso K.
    void guardar_pal(const std::vector<std::string>& tray, int K, const std::string& p) {
        for (size_t t = 0; t < tray.size() && hay_lugar(); ++t)
            pal_.emplace(tray[t], EntradaPal{K - static_cast<int>(t), p});
    }

    int limite_;
    bool usar_cache_;
    size_t max_cache_;
    std::vector<Familia> fams_;
    std::unordered_map<std::string, EntradaPal> pal_;
    std::unordered_map<std::string, EntradaLychrel> lyc_;
};

static std::string a_texto(const py::handle& h) {
    return py::str(h).cast<std::string>();  // acepta int de Python (cualquier tamaño) o str
}

PYBIND11_MODULE(lychrel_s2, m) {
    m.doc() = "System 2: verificador exacto de invertir-y-sumar con caché de trayectorias";

    py::class_<Resultado>(m, "Resultado")
        .def_readonly("n", &Resultado::n)
        .def_readonly("palindromo", &Resultado::palindromo)
        .def_readonly("iteraciones", &Resultado::iteraciones)
        .def_readonly("valor", &Resultado::valor)
        .def_readonly("candidato_lychrel", &Resultado::candidato_lychrel)
        .def_readonly("limite", &Resultado::limite)
        .def_readonly("por_cache", &Resultado::por_cache)
        .def_readonly("familia", &Resultado::familia)
        .def_readonly("paso_union", &Resultado::paso_union)
        .def("a_dict", [](const Resultado& r) {
            py::dict d;
            d["n"] = r.n; d["palindromo"] = r.palindromo; d["iteraciones"] = r.iteraciones;
            d["valor"] = r.valor; d["candidato_lychrel"] = r.candidato_lychrel; d["limite"] = r.limite;
            d["por_cache"] = r.por_cache; d["familia"] = r.familia; d["paso_union"] = r.paso_union;
            return d;
        })
        .def("__repr__", [](const Resultado& r) {
            if (r.palindromo)
                return "<" + r.n + ": palíndromo " + r.valor + " en " + std::to_string(r.iteraciones) +
                       " iteraciones" + (r.por_cache ? " (caché)" : "") + ">";
            return "<" + r.n + ": candidato Lychrel (límite " + std::to_string(r.limite) + ")" +
                   (r.familia.empty() ? std::string(", semilla nueva")
                                      : ", familia " + r.familia + " desde el paso " + std::to_string(r.paso_union)) +
                   ">";
        });

    py::class_<Verificador>(m, "Verificador")
        .def(py::init<int, bool, size_t>(), py::arg("limite") = 1000, py::arg("usar_cache") = true,
             py::arg("max_cache") = 5'000'000)
        .def("verificar",
             [](Verificador& v, py::handle n, int lim) {
                 std::string s = a_texto(n);
                 py::gil_scoped_release nogil;
                 return v.verificar(s, lim);
             },
             py::arg("n"), py::arg("limite") = 0,
             "Verifica n. limite > 0 sustituye al límite del verificador (verificación rápida).")
        .def("verificar_lote",
             [](Verificador& v, py::iterable ns, int lim) {
                 std::vector<std::string> v_ns;
                 for (auto h : ns) v_ns.push_back(a_texto(h));
                 py::gil_scoped_release nogil;
                 return v.verificar_lote(v_ns, lim);
             },
             py::arg("numeros"), py::arg("limite") = 0)
        .def("limpiar_cache", &Verificador::limpiar_cache)
        .def_property_readonly("tam_cache", &Verificador::tam_cache)
        .def_property_readonly("num_familias", &Verificador::num_familias)
        .def_property_readonly("limite", &Verificador::limite);
}
