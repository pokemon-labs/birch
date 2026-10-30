// ItemObs and AbilityObs: what each format and each Assumptions rules out.
#include "model/ability_obs.hpp"
#include "model/item_obs.hpp"
#include <cstdio>
int main() {
  using hoenn::Species; using A = hoenn::Ability; using I = hoenn::Item;
  const auto N = birch::Assumptions::None, C = birch::Assumptions::Competitive;
  int f = 0;
  birch::AbilityObs h(Species::Houndoom, birch::Format::OU, C);
  if (!h[A::EarlyBird] || !h[A::FlashFire] || h[A::Intimidate] || h[A::None]) { puts("houndoom"); ++f; }
  for (birch::Format fm : {birch::Format::Hackmons, birch::Format::Custom}) {
    birch::AbilityObs x(Species::Blissey, fm, C);
    if (!x[A::None] || !x[A::Intimidate] || !x[A::NaturalCure]) { puts("ability hackmons/custom"); ++f; }
  }
  birch::ItemObs sn(Species::Snorlax, birch::Format::OU, N), sc(Species::Snorlax, birch::Format::OU, C);
  if (!sn[I::DeepSeaTooth] || !sn[I::AguavBerry] || sn[I::QuickClaw] || sn[I::BrightPowder]) { puts("item ou none"); ++f; }
  if (sc[I::DeepSeaTooth] || sc[I::AguavBerry] || !sc[I::Leftovers] || !sc[I::None]) { puts("item ou competitive"); ++f; }
  birch::ItemObs cl(Species::Clamperl, birch::Format::OU, C);
  if (!cl[I::DeepSeaTooth] || cl[I::ThickClub]) { puts("item clamperl"); ++f; }
  birch::ItemObs hk(Species::Snorlax, birch::Format::Hackmons, N), cu(Species::Snorlax, birch::Format::Custom, N);
  if (!hk[I::QuickClaw] || hk[I::BrightPowder] || !cu[I::BrightPowder] || !cu[I::LaxIncense]) { puts("item hackmons/custom"); ++f; }
  birch::AbilityObs st(Species::Starmie, birch::Format::OU, C), stn(Species::Starmie, birch::Format::OU, N);
  if (st[A::Illuminate] || !st[A::NaturalCure] || !stn[A::Illuminate]) { puts("starmie"); ++f; }
  birch::AbilityObs mw(Species::Marowak, birch::Format::OU, C);
  if (mw[A::LightningRod] || !mw[A::RockHead]) { puts("marowak"); ++f; }
  birch::AbilityObs ee(Species::Eevee, birch::Format::OU, C), pl(Species::Plusle, birch::Format::OU, C);
  if (!ee[A::RunAway] || !pl[A::Plus] || ee.empty()) { puts("only useless kept"); ++f; }
  birch::AbilityObs sk(Species::Skarmory, birch::Format::OU, C), fo(Species::Forretress, birch::Format::OU, C);
  if (sk[A::Sturdy] || !sk[A::KeenEye] || !fo[A::Sturdy]) { puts("sturdy"); ++f; }
  birch::AbilityObs hc(Species::Snorlax, birch::Format::Custom, C);
  if (hc[A::Stench] || !hc[A::None] || !hc[A::Levitate]) { puts("custom competitive"); ++f; }
  printf("%d failures\n", f); return f;
}
