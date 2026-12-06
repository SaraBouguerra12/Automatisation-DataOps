import { LayoutDashboard, ScanSearch, UserCheck, FlaskConical, Database, Settings } from "lucide-react";

export const NAV_ITEMS = [
  { title: "Tableau de bord", url: "/", icon: LayoutDashboard },
  { title: "Modération", url: "/moderation", icon: ScanSearch },
  { title: "Révision humaine", url: "/revision", icon: UserCheck },
  { title: "Expériences ML", url: "/experiences", icon: FlaskConical },
  { title: "Données et qualité", url: "/donnees", icon: Database },
  { title: "Paramètres", url: "/parametres", icon: Settings },
] as const;
