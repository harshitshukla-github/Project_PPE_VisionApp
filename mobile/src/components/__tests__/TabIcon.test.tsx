import { SymbolView } from "expo-symbols";
import type { ReactElement } from "react";

import { tabIcon } from "../TabIcon";

/** The element a tab icon returns, before any platform picks its name. */
function element(focused: boolean) {
  const Icon = tabIcon("camera", "camera.fill", "photo_camera");
  return Icon({ color: "#123456", size: 25, focused }) as ReactElement<{
    name: unknown;
    tintColor: unknown;
    size: number;
  }>;
}

it("names the symbol for every platform: SF Symbol on iOS, Material Symbol on Android and the web", () => {
  const icon = element(false);

  expect(icon.type).toBe(SymbolView);
  expect(icon.props.name).toEqual({ ios: "camera", android: "photo_camera", web: "photo_camera" });
});

it("fills the iOS symbol while the tab is selected; Android keeps the same symbol", () => {
  expect(element(true).props.name).toEqual({
    ios: "camera.fill",
    android: "photo_camera",
    web: "photo_camera",
  });
});

it("takes its colour and size from the tab bar", () => {
  const icon = element(true);

  expect(icon.props.tintColor).toBe("#123456");
  expect(icon.props.size).toBe(25);
});
