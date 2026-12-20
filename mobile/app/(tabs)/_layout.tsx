import { Tabs } from "expo-router";

import { tabIcon } from "../../src/components/TabIcon";

export default function TabsLayout() {
  return (
    <Tabs>
      <Tabs.Screen
        name="index"
        options={{ title: "Home", tabBarIcon: tabIcon("house", "house.fill", "home") }}
      />
      <Tabs.Screen
        name="capture"
        options={{ title: "Capture", tabBarIcon: tabIcon("camera", "camera.fill", "photo_camera") }}
      />
      <Tabs.Screen
        name="history"
        options={{ title: "History", tabBarIcon: tabIcon("clock", "clock.fill", "history") }}
      />
    </Tabs>
  );
}
