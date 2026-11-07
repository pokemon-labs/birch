// Python properties for C++ struct fields, one line each:
//
//     py::class_<hoenn::Side> side(m, "Side");
//     FIELD(side, pokemon);
//     FIELD(side, active);
//     FIELD(side, knocked_off);      // a bitfield
//     FIELD_AS(stats, "def_", def);  // `def` is a Python keyword
//     finish(side);
//
// A property reads and writes the field in place, whatever its declared type,
// so a field that becomes (or stops being) a bitfield, or changes between an
// integer and an enum, needs no change here:
//
//   integer, enum   an int. A write is range-checked, then read back: a value
//                   the field can't hold (300 in a 3-bit field) leaves it as it
//                   was and raises ValueError.
//   bool            a bool.
//   std::optional   None when empty, else its value as above.
//   struct          a reference into the owner (`battle.sides[0]` is the
//                   battle's Side, not a copy), which keeps the owner alive. A
//                   write copies another object of that type into it.
//   array           an Array, the same in place per element (index, len,
//                   iterate, write); a write takes a sequence of its length.
//
// finish(cls) adds `fields` (the names, in order), __repr__ (the scalar
// fields), __eq__ when the type has ==, and copy() / __copy__ / __deepcopy__,
// which give an owned copy.
//
// A field hoenn adds isn't in Python until a FIELD line names it; a field it
// renames or removes breaks the build.

#pragma once

#include <pybind11/pybind11.h>

#include <array>
#include <concepts>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <typeindex>
#include <vector>

namespace birch::fields {

namespace py = pybind11;

template <class T> struct is_optional : std::false_type {};
template <class T> struct is_optional<std::optional<T>> : std::true_type {};
template <class T> struct is_std_array : std::false_type {};
template <class T, size_t N> struct is_std_array<std::array<T, N>> : std::true_type {};

// Read and written by reference (structs and arrays), never a bitfield.
template <class F>
inline constexpr bool by_ref = std::is_array_v<F> || is_std_array<F>::value ||
                               (std::is_class_v<F> && !is_optional<F>::value);

template <class F> py::object to_py(const F& v) {
  if constexpr (is_optional<F>::value) {
    return v ? to_py(*v) : py::none();
  } else if constexpr (std::is_same_v<F, bool>) {
    return py::bool_(v);
  } else if constexpr (std::is_enum_v<F>) {
    return py::int_(static_cast<long long>(static_cast<std::underlying_type_t<F>>(v)));
  } else {
    static_assert(std::is_integral_v<F>, "FIELD: unsupported scalar type");
    return py::int_(v);
  }
}

template <class F> F from_py(py::handle v) {
  if constexpr (is_optional<F>::value) {
    if (v.is_none()) return std::nullopt;
    return F(from_py<typename F::value_type>(v));
  } else if constexpr (std::is_same_v<F, bool>) {
    if (!py::isinstance<py::bool_>(v)) throw py::type_error("expected a bool");
    return v.cast<bool>();
  } else {
    using U = std::conditional_t<std::is_enum_v<F>, std::underlying_type<F>, std::type_identity<F>>::type;
    static_assert(std::is_integral_v<U>, "FIELD: unsupported scalar type");
    if (!py::isinstance<py::int_>(v)) throw py::type_error("expected an int");
    const long long x = v.cast<long long>();
    if (x < static_cast<long long>(std::numeric_limits<U>::min()) ||
        (x > 0 && static_cast<unsigned long long>(x) > std::numeric_limits<U>::max())) {
      throw py::value_error(std::to_string(x) + " is out of range");
    }
    return F(U(x));
  }
}

// A C array or std::array in place: its elements, read and written as fields.
struct Array {
  void* data;
  size_t size;
  size_t stride;
  py::object owner;
  py::object (*get)(void* element, py::handle owner);
  void (*set)(void* element, py::handle value);

  void* at(py::ssize_t i) const {
    if (i < 0) i += py::ssize_t(size);
    if (i < 0 || size_t(i) >= size) throw py::index_error("index out of range");
    return static_cast<char*>(data) + size_t(i) * stride;
  }
};

template <class E> py::object get_ref(E& e, py::handle owner);
template <class E> void set_ref(E& e, py::handle v);

template <class E> py::object make_array(E* data, size_t n, py::handle owner) {
  return py::cast(Array{data, n, sizeof(E), py::reinterpret_borrow<py::object>(owner),
                        [](void* p, py::handle o) { return get_ref(*static_cast<E*>(p), o); },
                        [](void* p, py::handle v) { set_ref(*static_cast<E*>(p), v); }});
}

template <class E> py::object get_ref(E& e, py::handle owner) {
  if constexpr (std::is_array_v<E>) {
    return make_array(e, std::extent_v<E>, owner);
  } else if constexpr (is_std_array<E>::value) {
    return make_array(e.data(), e.size(), owner);
  } else if constexpr (by_ref<E>) {
    return py::cast(&e, py::return_value_policy::reference_internal, owner);
  } else {
    return to_py(e);
  }
}

template <class E> void set_ref(E& e, py::handle v) {
  if constexpr (std::is_array_v<E> || is_std_array<E>::value) {
    const py::sequence seq = py::reinterpret_borrow<py::sequence>(v);
    const size_t n = std::size(e);
    if (seq.size() != n) throw py::value_error("expected " + std::to_string(n) + " values");
    static_assert(std::is_trivially_copyable_v<E>);
    E old;
    std::memcpy(&old, &e, sizeof(E));
    try {
      for (size_t i = 0; i < n; i++) set_ref(e[i], seq[i]);
    } catch (...) {
      std::memcpy(&e, &old, sizeof(E));
      throw;
    }
  } else if constexpr (by_ref<E>) {
    if (!py::isinstance<E>(v)) {
      throw py::type_error("expected a " + std::string(py::str(py::type::of<E>().attr("__name__"))));
    }
    e = v.cast<const E&>();
  } else {
    e = from_py<E>(v);
  }
}

// The field names per bound type, for finish().
inline std::map<std::type_index, std::vector<std::string>>& registry() {
  static std::map<std::type_index, std::vector<std::string>> names;
  return names;
}

template <class Class, class Get, class Set>
void bind_field(Class& cls, const char* name, Get get, Set set) {
  using T = typename Class::type;
  cls.def_property(
      name, [get](py::object self) { return get(self.cast<T&>(), self); },
      [set](T& t, py::handle v) { set(t, v); });
  registry()[typeid(T)].push_back(name);
}

template <class Class> Class& finish(Class& cls) {
  using T = typename Class::type;
  const std::vector<std::string> names = registry()[typeid(T)];
  py::tuple fields(names.size());
  for (size_t i = 0; i < names.size(); i++) fields[i] = py::str(names[i]);
  cls.attr("fields") = fields;
  cls.def("__repr__", [names](py::object self) {
    std::string out = py::str(py::type::of(self).attr("__name__"));
    out += "(";
    bool first = true;
    for (const std::string& n : names) {
      const py::object v = self.attr(n.c_str());
      if (!py::isinstance<py::int_>(v) && !v.is_none()) continue;  // bools are ints
      out += (first ? "" : ", ") + n + "=" + std::string(py::repr(v));
      first = false;
    }
    return out + ")";
  });
  if constexpr (std::equality_comparable<T>) {
    cls.def("__eq__", [](const T& a, py::handle b) {
      return py::isinstance<T>(b) && a == b.cast<const T&>();
    });
    cls.attr("__hash__") = py::none();
  }
  cls.def("copy", [](const T& t) { return T(t); }, "An owned copy.");
  cls.def("__copy__", [](const T& t) { return T(t); });
  cls.def("__deepcopy__", [](const T& t, py::handle) { return T(t); });
  return cls;
}

// Registers Array; once per module, before any FIELD that reads an array.
inline void bind_array(py::module_& m) {
  py::class_<Array>(m, "Array", "A struct's array field in place.")
      .def("__len__", [](const Array& a) { return a.size; })
      .def("__getitem__", [](const Array& a, py::ssize_t i) { return a.get(a.at(i), a.owner); })
      .def("__setitem__", [](Array& a, py::ssize_t i, py::handle v) { a.set(a.at(i), v); })
      .def("__iter__", [](const Array& a) {
        py::list out;
        for (size_t i = 0; i < a.size; i++) out.append(a.get(a.at(py::ssize_t(i)), a.owner));
        return py::iter(out);
      })
      .def("__eq__", [](const Array& a, py::handle b) {
        if (!py::isinstance<py::sequence>(b)) return false;
        const py::sequence s = py::reinterpret_borrow<py::sequence>(b);
        if (s.size() != a.size) return false;
        for (size_t i = 0; i < a.size; i++) {
          if (!a.get(a.at(py::ssize_t(i)), a.owner).equal(s[i])) return false;
        }
        return true;
      })
      .def("__repr__", [](const Array& a) {
        std::string out = "[";
        for (size_t i = 0; i < a.size; i++) {
          out += (i ? ", " : "") + std::string(py::repr(a.get(a.at(py::ssize_t(i)), a.owner)));
        }
        return out + "]";
      });
}

} // namespace birch::fields

// The member's own name in Python.
#define FIELD(cls, member) FIELD_AS(cls, #member, member)

// The member under another Python name (`def` is a keyword).
#define FIELD_AS(cls, pyname, member)                                                        \
  ::birch::fields::bind_field(                                                               \
      cls, pyname,                                                                           \
      [](auto& t, ::pybind11::handle self) -> ::pybind11::object {                           \
        using F = std::remove_cvref_t<decltype(t.member)>;                                   \
        if constexpr (::birch::fields::by_ref<F>) {                                          \
          return ::birch::fields::get_ref(t.member, self);                                   \
        } else {                                                                             \
          return ::birch::fields::to_py(F(t.member));                                        \
        }                                                                                    \
      },                                                                                     \
      [](auto& t, ::pybind11::handle v) {                                                    \
        using F = std::remove_cvref_t<decltype(t.member)>;                                   \
        if constexpr (::birch::fields::by_ref<F>) {                                          \
          ::birch::fields::set_ref(t.member, v);                                             \
        } else {                                                                             \
          const F old = t.member;                                                            \
          const F x = ::birch::fields::from_py<F>(v);                                        \
          t.member = x;                                                                      \
          if (!(F(t.member) == x)) {                                                         \
            t.member = old;                                                                  \
            throw ::pybind11::value_error(std::string(pyname) + ": " +                       \
                                          std::string(::pybind11::repr(v)) +                 \
                                          " doesn't fit the field");                         \
          }                                                                                  \
        }                                                                                    \
      })
