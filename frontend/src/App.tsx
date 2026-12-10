import { Component, useEffect, useState, type MouseEvent, type ReactNode } from "react";
import {
  Column, Grid, Header, HeaderGlobalAction, HeaderGlobalBar, HeaderMenuButton, HeaderMenuItem, HeaderName,
  HeaderNavigation, HeaderSideNavItems, SideNav, SideNavItems, SkipToContent,
} from "@carbon/react";
import { Translate } from "@carbon/icons-react";
import { useI18n } from "./lib/i18n";
import { SECTIONS, scrollToId } from "./lib/scroll";
import Models from "./sections/Models";
import Compare from "./sections/Compare";
import Predict from "./sections/Predict";

class Boundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };
  static getDerivedStateFromError(error: Error) {
    return { error };
  }
  render() {
    if (this.state.error)
      return (
        <div className="state" role="alert" style={{ padding: "2rem" }}>
          <strong>Something went wrong.</strong>
          <code>{this.state.error.message}</code>
        </div>
      );
    return this.props.children;
  }
}

/** Kuri sekcija šiuo metu matoma (navigacijos paryškinimui). */
function useScrollSpy(ids: readonly string[]) {
  const [active, setActive] = useState(ids[0]);
  useEffect(() => {
    const onScroll = () => {
      const y = window.scrollY + 120;
      let cur = ids[0];
      for (const id of ids) {
        const el = document.getElementById(id);
        if (el && el.offsetTop <= y) cur = id;
      }
      if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) cur = ids[ids.length - 1];
      setActive(cur);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => {
      window.removeEventListener("scroll", onScroll);
      window.removeEventListener("resize", onScroll);
    };
  }, [ids]);
  return active;
}

const IDS = SECTIONS.map((s) => s.id);

export default function App() {
  const { t, lang, setLang } = useI18n();
  const active = useScrollSpy(IDS);
  const [navOpen, setNavOpen] = useState(false);
  const [model, setModel] = useState("nn_main");

  // atidarius puslapį su #fragmentu — nuslinkti, kai sekcijos jau sugeneruotos
  useEffect(() => {
    const id = location.hash.slice(1);
    if (id) setTimeout(() => document.getElementById(id)?.scrollIntoView(), 300);
  }, []);

  const go = (id: string) => (e: MouseEvent) => {
    e.preventDefault();
    setNavOpen(false);
    scrollToId(id);
  };
  const pickModel = (id: string) => {
    setModel(id);
    requestAnimationFrame(() => scrollToId("modeliai"));
  };

  const items = SECTIONS.map((s) => (
    <HeaderMenuItem key={s.id} href={`#${s.id}`} isActive={active === s.id} aria-current={active === s.id ? "true" : undefined} onClick={go(s.id)}>
      {t(s.key)}
    </HeaderMenuItem>
  ));

  return (
    <>
      <Header aria-label={t("app.title")}>
        <SkipToContent href="#turinys" />
        <HeaderMenuButton aria-label={navOpen ? "Close menu" : "Open menu"} onClick={() => setNavOpen(!navOpen)} isActive={navOpen} aria-expanded={navOpen} />
        <HeaderName href="#modeliai" prefix="NT" onClick={go("modeliai")}>
          {t("app.subtitle")}
        </HeaderName>
        <HeaderNavigation aria-label={t("app.title")}>{items}</HeaderNavigation>
        <HeaderGlobalBar>
          <HeaderGlobalAction aria-label={t("lang.switch")} tooltipAlignment="end" onClick={() => setLang(lang === "lt" ? "en" : "lt")}>
            <Translate size={20} />
          </HeaderGlobalAction>
        </HeaderGlobalBar>
        <SideNav aria-label={t("app.title")} expanded={navOpen} isPersistent={false} onSideNavBlur={() => setNavOpen(false)}>
          <SideNavItems>
            <HeaderSideNavItems>{items}</HeaderSideNavItems>
          </SideNavItems>
        </SideNav>
      </Header>

      <main id="turinys" className="app-main">
        <Boundary><Models selected={model} onSelect={setModel} /></Boundary>
        <Boundary><Predict model={model} /></Boundary>
        <Boundary><Compare onPick={pickModel} /></Boundary>
      </main>

      <footer className="footer">
        <Grid>
          <Column sm={4} md={8} lg={16}>
            <div className="footer-inner">
              <span>{t("foot.data")}</span>
              <a href="/api/docs" target="_blank" rel="noreferrer">{t("foot.api")}</a>
            </div>
          </Column>
        </Grid>
      </footer>
    </>
  );
}
