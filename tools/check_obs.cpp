// ItemObs and AbilityObs: what each format and each Assumptions rules out.
#include "model/ability_obs.hpp"
#include "model/item_obs.hpp"
#include <cstdio>
int main() {
  using namespace birch; using hoenn::Species; using A = hoenn::Ability; using I = hoenn::Item;
  const auto N = Assumptions::None, C = Assumptions::Competitive;
  int f = 0;
  AbilityObs h(Species::Houndoom, Format::OU, C);
  if (!h[A::EarlyBird] || !h[A::FlashFire] || h[A::Intimidate] || h[A::None]) { puts("houndoom"); ++f; }
  for (Format fm : {Format::Hackmons, Format::Custom}) {
    AbilityObs x(Species::Blissey, fm, C);
    if (!x[A::None] || !x[A::Intimidate] || !x[A::NaturalCure]) { puts("ability hackmons/custom"); ++f; }
  }
  ItemObs sn(Species::Snorlax, Format::OU, N), sc(Species::Snorlax, Format::OU, C);
  if (!sn[I::DeepSeaTooth] || !sn[I::AguavBerry] || sn[I::QuickClaw] || sn[I::BrightPowder]) { puts("item ou none"); ++f; }
  if (sc[I::DeepSeaTooth] || sc[I::AguavBerry] || !sc[I::Leftovers] || !sc[I::None]) { puts("item ou competitive"); ++f; }
  ItemObs cl(Species::Clamperl, Format::OU, C);
  if (!cl[I::DeepSeaTooth] || cl[I::ThickClub]) { puts("item clamperl"); ++f; }
  ItemObs hk(Species::Snorlax, Format::Hackmons, N), cu(Species::Snorlax, Format::Custom, N);
  if (!hk[I::QuickClaw] || hk[I::BrightPowder] || !cu[I::BrightPowder] || !cu[I::LaxIncense]) { puts("item hackmons/custom"); ++f; }
  AbilityObs st(Species::Starmie, Format::OU, C), stn(Species::Starmie, Format::OU, N);
  if (st[A::Illuminate] || !st[A::NaturalCure] || !stn[A::Illuminate]) { puts("starmie"); ++f; }
  AbilityObs mw(Species::Marowak, Format::OU, C);
  if (mw[A::LightningRod] || !mw[A::RockHead]) { puts("marowak"); ++f; }
  AbilityObs ee(Species::Eevee, Format::OU, C), pl(Species::Plusle, Format::OU, C);
  if (!ee[A::RunAway] || !pl[A::Plus] || ee.empty()) { puts("only useless kept"); ++f; }
  AbilityObs sk(Species::Skarmory, Format::OU, C), fo(Species::Forretress, Format::OU, C);
  if (sk[A::Sturdy] || !sk[A::KeenEye] || !fo[A::Sturdy]) { puts("sturdy"); ++f; }
  AbilityObs hc(Species::Snorlax, Format::Custom, C);
  if (hc[A::Stench] || !hc[A::None] || !hc[A::Levitate]) { puts("custom competitive"); ++f; }
  printf("%d failures\n", f); return f;
}
