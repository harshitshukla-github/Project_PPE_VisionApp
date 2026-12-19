import { Text } from "react-native";
import { fireEvent, renderRouter, screen, within } from "expo-router/testing-library";

import TabsLayout from "../(tabs)/_layout";

/** The real tab layout, with stand-ins for the three screens: this tests the tab bar only. */
async function renderTabs() {
  await renderRouter(
    {
      "(tabs)/_layout": TabsLayout,
      "(tabs)/index": () => <Text>HOME-STUB</Text>,
      "(tabs)/capture": () => <Text>CAPTURE-STUB</Text>,
      "(tabs)/history": () => <Text>HISTORY-STUB</Text>,
    },
    { initialUrl: "/" },
  );
  await screen.findByText("HOME-STUB");
}

function tab(label: string) {
  return screen.getByRole("button", { name: new RegExp(`^${label}, tab`) });
}

/**
 * The tab bar draws each icon twice, selected and not, and fades between them.
 * Returns each one's SF Symbol and colour.
 */
function iconsOf(label: string) {
  return within(tab(label))
    .getAllByTestId("tab-icon")
    .map((icon) => ({ name: icon.props.name, color: icon.props.tintColor }));
}

it("gives each tab an icon instead of a placeholder", async () => {
  await renderTabs();

  expect(iconsOf("Home").map((i) => i.name).sort()).toEqual(["house", "house.fill"]);
  expect(iconsOf("Capture").map((i) => i.name).sort()).toEqual(["camera", "camera.fill"]);
  expect(iconsOf("History").map((i) => i.name).sort()).toEqual(["clock", "clock.fill"]);
});

it("colours each icon like its label: the filled one in the selected colour", async () => {
  await renderTabs();

  for (const label of ["Home", "Capture", "History"]) {
    const icons = iconsOf(label);
    const filled = icons.find((i) => i.name.endsWith(".fill"));
    const outline = icons.find((i) => !i.name.endsWith(".fill"));
    expect(filled?.color).not.toEqual(outline?.color);
  }
  // All three tabs use the same two colours.
  const colours = new Set(["Home", "Capture", "History"].flatMap((l) => iconsOf(l).map((i) => i.color)));
  expect(colours.size).toBe(2);
});

it("keeps the icons when another tab is selected", async () => {
  await renderTabs();

  fireEvent.press(tab("History"));
  expect(await screen.findByText("HISTORY-STUB")).toBeTruthy();

  expect(tab("History").props.accessibilityState).toMatchObject({ selected: true });
  expect(iconsOf("History")).toHaveLength(2);
  expect(iconsOf("Home")).toHaveLength(2);
});
