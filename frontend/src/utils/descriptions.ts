const ACTIVITY_DESCRIPTIONS: Record<string, string> = {
  standing: "Person is standing.",
  sitting: "Person is sitting.",
  walking: "Person is walking.",
  running: "Person is running.",
  jumping: "Person is jumping.",
  waving: "Person is waving.",
  raising_hand: "Person is raising their hand.",
  falling: "Person is falling.",
  typing: "Person is typing on a laptop.",
  using_laptop: "Person is using a laptop.",
  using_phone: "Person is talking on a phone.",
  drinking: "Person is drinking from a cup.",
  eating: "Person is eating.",
  reading: "Person is reading.",
  writing: "Person is writing.",
  sleeping: "Person is sleeping.",
  exercising: "Person is exercising.",
  push_ups: "Person is doing push-ups.",
  squats: "Person is doing squats.",
  stretching: "Person is stretching.",
  smiling: "Person is smiling.",
  picking_up_backpack: "Person picked up a backpack.",
  unknown: "Person's activity is unclear.",
};

export function describeActivity(label: string, serverDescription?: string): string {
  if (serverDescription) {
    return serverDescription;
  }
  return (
    ACTIVITY_DESCRIPTIONS[label] ??
    `Person is ${label.replace(/_/g, " ")}.`
  );
}
