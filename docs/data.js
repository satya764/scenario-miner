window.DEMO = [
 {
  "id": "ego_left_turn",
  "text": "The self-driving car makes a left turn",
  "paraphrases": [
   "ego vehicle turning left",
   "our car takes a left"
  ],
  "scenario": "04127f9a-8ef0-425f-9e8f-3d14f014ff29",
  "clip": "clips/ego_left_turn.gif",
  "correct": true,
  "start_s": 5.6,
  "end_s": 9.1,
  "n_tracks": 1,
  "precision_held_out": [
   6,
   7
  ],
  "precision_all": [
   14,
   15
  ]
 },
 {
  "id": "ego_right_turn",
  "text": "The self-driving car makes a right turn",
  "paraphrases": [
   "AV turns right",
   "ego takes a right turn"
  ],
  "scenario": "020eb6fa-c82e-40cc-bd37-ae6992391142",
  "clip": "clips/ego_right_turn.gif",
  "correct": true,
  "start_s": 0.3,
  "end_s": 4.2,
  "n_tracks": 1,
  "precision_held_out": [
   7,
   8
  ],
  "precision_all": [
   15,
   16
  ]
 },
 {
  "id": "ego_hard_brake",
  "text": "The self-driving car brakes hard",
  "paraphrases": [
   "sudden hard braking by the ego car",
   "AV slams on the brakes"
  ],
  "scenario": "02491617-bad6-4ad0-aead-e8cabc6bb48c",
  "clip": "clips/ego_hard_brake.gif",
  "correct": true,
  "start_s": 5.5,
  "end_s": 6.3,
  "n_tracks": 1,
  "precision_held_out": [
   6,
   7
  ],
  "precision_all": [
   16,
   17
  ]
 },
 {
  "id": "ped_crossing_ahead",
  "text": "A pedestrian crosses in front of the self-driving car",
  "paraphrases": [
   "someone walks across the road ahead of the AV",
   "pedestrian crossing the ego car's path"
  ],
  "scenario": "096b0afc-973d-4c03-a9b9-5cf52239035d",
  "clip": "clips/ped_crossing_ahead.gif",
  "correct": true,
  "start_s": 0.1,
  "end_s": 2.8,
  "n_tracks": 1,
  "precision_held_out": [
   5,
   7
  ],
  "precision_all": [
   10,
   13
  ]
 },
 {
  "id": "cut_in",
  "text": "Another vehicle cuts in front of the self-driving car",
  "paraphrases": [
   "a car merges into the AV's lane right in front of it",
   "vehicle cutting in ahead of ego"
  ],
  "scenario": "00404e6d-ff66-460e-8f22-bc61fc9f7f9d",
  "clip": "clips/cut_in.gif",
  "correct": true,
  "start_s": 8.2,
  "end_s": 9.6,
  "n_tracks": 1,
  "precision_held_out": [
   0,
   0
  ],
  "precision_all": [
   6,
   6
  ]
 },
 {
  "id": "ego_lane_change",
  "text": "The self-driving car changes lanes",
  "paraphrases": [
   "AV switches lanes",
   "ego moves over into the next lane"
  ],
  "scenario": "01dc8c71-9e9b-483b-91a5-e71d093659ee",
  "clip": "clips/ego_lane_change.gif",
  "correct": true,
  "start_s": 2.4,
  "end_s": 4.4,
  "n_tracks": 1,
  "precision_held_out": [
   7,
   7
  ],
  "precision_all": [
   15,
   16
  ]
 },
 {
  "id": "unprotected_left",
  "text": "The self-driving car turns left at an intersection while traffic comes the other way",
  "paraphrases": [
   "unprotected left turn with oncoming cars",
   "ego turning left across oncoming traffic at a junction"
  ],
  "scenario": "06a5eed4-52cc-45a3-ad5e-a848610dbb42",
  "clip": "clips/unprotected_left.gif",
  "correct": true,
  "start_s": 1.7,
  "end_s": 3.1,
  "n_tracks": 1,
  "precision_held_out": [
   5,
   6
  ],
  "precision_all": [
   6,
   7
  ]
 },
 {
  "id": "jaywalking",
  "text": "A pedestrian walks in the road outside a crosswalk",
  "paraphrases": [
   "jaywalker",
   "someone walking in traffic lanes away from any crosswalk"
  ],
  "scenario": "05dcdf37-a472-432c-b576-3379edaff68b",
  "clip": "clips/jaywalking.gif",
  "correct": true,
  "start_s": 0.2,
  "end_s": 8.5,
  "n_tracks": 6,
  "precision_held_out": [
   3,
   5
  ],
  "precision_all": [
   8,
   14
  ]
 },
 {
  "id": "queued_behind_stopped",
  "text": "The self-driving car waits stopped behind a stopped vehicle for at least 2 seconds",
  "paraphrases": [
   "AV stuck in a queue behind a stopped car",
   "ego stopped in traffic behind another car"
  ],
  "scenario": "0058ed53-93bf-42a7-9bba-6df3f6ce20f5",
  "clip": "clips/queued_behind_stopped.gif",
  "correct": true,
  "start_s": 0.1,
  "end_s": 2.2,
  "n_tracks": 1,
  "precision_held_out": [
   8,
   8
  ],
  "precision_all": [
   20,
   20
  ]
 },
 {
  "id": "cyclist_near",
  "text": "A cyclist comes within 5 m of the self-driving car",
  "paraphrases": [
   "bike rider less than 5 metres from the AV",
   "cyclist within 5 m of ego"
  ],
  "scenario": "02eb864b-0f8d-4e20-8f61-87425c8302c6",
  "clip": "clips/cyclist_near.gif",
  "correct": true,
  "start_s": 4.2,
  "end_s": 4.9,
  "n_tracks": 1,
  "precision_held_out": [
   0,
   0
  ],
  "precision_all": [
   5,
   5
  ]
 },
 {
  "id": "bus_near",
  "text": "A bus comes within 10 m of the self-driving car",
  "paraphrases": [
   "the AV is less than 10 metres from a bus",
   "bus within 10 m of ego"
  ],
  "scenario": "001f9701-34f9-4811-bcbb-8cf1a412fb0e",
  "clip": "clips/bus_near.gif",
  "correct": true,
  "start_s": 1.1,
  "end_s": 1.7,
  "n_tracks": 1,
  "precision_held_out": [
   0,
   0
  ],
  "precision_all": [
   12,
   12
  ]
 },
 {
  "id": "ped_in_crosswalk_ahead",
  "text": "A pedestrian is in a crosswalk in front of the self-driving car",
  "paraphrases": [
   "someone on the zebra crossing ahead of the AV",
   "pedestrian using the crosswalk ahead of ego"
  ],
  "scenario": "01069700-248e-4881-843a-d41206389020",
  "clip": "clips/ped_in_crosswalk_ahead.gif",
  "correct": true,
  "start_s": 7.2,
  "end_s": 10.7,
  "n_tracks": 1,
  "precision_held_out": [
   6,
   6
  ],
  "precision_all": [
   14,
   14
  ]
 },
 {
  "id": "jaywalking",
  "text": "A pedestrian walks in the road outside a crosswalk",
  "paraphrases": [
   "jaywalker",
   "someone walking in traffic lanes away from any crosswalk"
  ],
  "scenario": "0a9b90a9-86df-4fd7-be37-89bb61543c28",
  "clip": "clips/jaywalking_false.gif",
  "correct": false,
  "start_s": 0.2,
  "end_s": 10.5,
  "n_tracks": 4,
  "precision_held_out": [
   3,
   5
  ],
  "precision_all": [
   8,
   14
  ]
 }
];
